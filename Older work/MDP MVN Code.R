library("mvtnorm")
library(corpcor)


#Now try the QP solution


#########################################################
###Leave-One-Out [LOO]  algorithm function
### Reads in sample data
### Outputs the LOO eigenvalues
#########################################################
LOOEigen.fn<-function(sample.dat){
  ### Proposed Solution: 
  #* Leave-One-Out data point (i) from sample data,
  #* Create PCA using the n-1 data.
  #* Project the ith datapoint into the PCA
  #* Use the variance of the projected points along the PCA axes as the eigenvalues
  #These project points are independent of the chosen axes, so their variances should not reflect the 'monotonic bias' introduced by the PCA.#########################################################
  samp.size=dim(sample.dat)[1]
  n.variables=dim(sample.dat)[2]
  LOO.projection=matrix(0,samp.size,n.variables) #Initialize matrix to hold the position of the LOO projected data
  LOO.Eigenvalues=1:n.variables
  for (i in 1:samp.size){#
    LOO.dat=sample.dat[-i,]  #Leave-One-Out data from sample
    LOO.PCA=princomp(LOO.dat) #Do the PCA
    
    #Project ith point into the PCA space
    LOO.projection[i,]=predict(LOO.PCA,newdata=t(sample.dat[i,]))
  }
  #  LOO.Eigenvalues= colVars(LOO.projection)
  for (i in 1:n.variables) LOO.Eigenvalues[i]=var(LOO.projection[,i])
  return(LOO.Eigenvalues)
}
#########################################################
#########################################################
########### MIKE's QP solution
QPSolution.fn<-function(PCA.Eigenvalues,LOO.Eigenvalues){
  require(quadprog) 
  df<-data.frame(PCA.Eigenvalues,LOO.Eigenvalues)
  n = dim(df)[1]
  Dmat = matrix(0, n, n)
  diag(Dmat) = 1
  dvec = (df[, "LOO.Eigenvalues"] - df[, "PCA.Eigenvalues"])
  Cmat = matrix(0, n - 1, n)
  diag(Cmat) = 1
  diag(Cmat[,2:n]) = -1
  Amat = t(Cmat)
  bvec = df[2:n,"PCA.Eigenvalues"] - df[1:(n-1), "PCA.Eigenvalues"]
  
  sol = solve.QP(Dmat,dvec,Amat,bvec=bvec)
  df$QP.Solution = df[, "PCA.Eigenvalues"] + sol$solution
  return(df)
}
#########################################################


##########################################################
### Covstar reconstitutes the sample covariance matrix ###
### Using the eigenvalues and eigenvectors             ###
### This could then give a 'Shrunk Covariance matrix   ###
##########################################################
CovStar.fn<-function(Eigenvalues=QP.solution,Eigenvectors){
  d.lambda<-diag(Eigenvalues)
  e.v<-Eigenvectors
  Covstar<-e.v%*%d.lambda%*%t(e.v)
  return(Covstar)
}
##########################################################

##################################
### END FUNCTIONS ######
##################################







#############################
### Identity distribution ###
#############################

p1=20; mu = rep(0,p1); sigma = diag(p1)
alpha=0.95
n.samp=50
#dist.limit <- stats::qchisq(alpha, df = p1)  #{r=(((n-1)*p1)/(n-p1))* qf(1-p,p1,n-p1)}
dist.limit <- stats::qf(alpha, df1 = p1, df2=n.samp )  #{r=(((n-1)*p1)/(n-p1))* qf(1-p,p1,n-p1)}

test.n=100
test.dat=rmvnorm(test.n,mu ,sigma)



sim.size=500
FalseAlarm.Rate.S=FalseAlarm.Rate.CC=FalseAlarm.Rate.QP=c()
c2=n.samp*(n.samp-p1) / (p1 * (n.samp-1) *(n.samp+1))
for (j in 1:sim.size){
  sample.dat = rmvnorm(n.samp,mu ,sigma); s=cov(sample.dat)

  #Calculate shrinkage covariance
  s.CC=cov.shrink(sample.dat,verbose = FALSE)
  
  #Calculate QP covariance
  PCA.Eigenvectors=eigen(cov(sample.dat))$vectors; PCA.Eigenvalues=eigen(cov(sample.dat))$value
  LOO.Eigenvalues<-LOOEigen.fn(sample.dat)           ### LOO Result  
  df<-QPSolution.fn(PCA.Eigenvalues,LOO.Eigenvalues) ### QP Solution
  s.QP=CovStar.fn(Eigenvalues=df$QP.Solution,Eigenvectors=PCA.Eigenvectors)
  
  T.square.S= T.square.CC= T.square.QP=c()
  
  for (i in 1:test.n){
  T.square.S[i] = c2*t(test.dat[i,])%*%solve(s)%*%test.dat[i,] 
  T.square.CC[i] = c2*t(test.dat[i,])%*%solve(s.CC)%*%test.dat[i,] 
  T.square.QP[i] = c2*t(test.dat[i,])%*%solve(s.QP)%*%test.dat[i,] 
}

  FalseAlarm.Rate.S[j]=length(which(T.square.S > dist.limit))/test.n
  FalseAlarm.Rate.CC[j]=length(which(T.square.CC > dist.limit))/test.n
  FalseAlarm.Rate.QP[j]=length(which(T.square.QP > dist.limit))/test.n
}

mean(FalseAlarm.Rate.S);mean(FalseAlarm.Rate.CC);mean(FalseAlarm.Rate.QP)

FA.data=data.frame(FA.Rate=c(FalseAlarm.Rate.S,FalseAlarm.Rate.CC,FalseAlarm.Rate.QP),
                   method=rep(c("Sample Cov","CorpCor","QuadraticProg"),each=sim.size))

require(ggplot2)
p<-ggplot(FA.data,aes(y=FA.Rate,x=method,colour=method))+geom_boxplot()+ geom_hline(yintercept = 0.05)+
  ylab("False Alarm Rate")+ggtitle("Identity Null distribution")+xlab(c("CC","QP","Sample S"))
p
#########################################







#########################################
## Repeat with Random Structure Data
n.variables=30
p1=n.variables; mu = rep(0,p1); #sigma = Sigma.matrix3
sigma = matrix(rnorm(p1*p1),ncol=p1)
sigma = crossprod(sigma)+ diag(rep(0.1, p1))
alpha=0.95
dist.limit <- stats::qchisq(alpha, df = p1)  #{r=(((n-1)*p1)/(n-p1))* qf(1-p,p1,n-p1)}

test.n=2000
test.dat=rmvnorm(test.n,mu ,sigma)



sim.size=500
FalseAlarm.Rate.S=FalseAlarm.Rate.CC=FalseAlarm.Rate.QP=c()
for (j in 1:sim.size){
  sample.dat = rmvnorm(50,mu ,sigma); s=cov(sample.dat)
  
  
  #Calculate shrinkage covariance
  s.CC=cov.shrink(sample.dat,verbose = FALSE)
  
  #Calcualte QP covariance
  PCA.Eigenvectors=eigen(cov(sample.dat))$vectors
  PCA.Eigenvalues=eigen(cov(sample.dat))$value
  LOO.Eigenvalues<-LOOEigen.fn(sample.dat)           ### LOO Result  
  df<-QPSolution.fn(PCA.Eigenvalues,LOO.Eigenvalues) ### QP Solution
  s.QP=CovStar.fn(Eigenvalues=df$QP.Solution,Eigenvectors=PCA.Eigenvectors)
  
  T.square.S= T.square.CC= T.square.QP=c()
  
  for (i in 1:test.n){
    T.square.S[i] = t(test.dat[i,])%*%solve(s)%*%test.dat[i,] 
    T.square.CC[i] = t(test.dat[i,])%*%solve(s.CC)%*%test.dat[i,] 
    T.square.QP[i] = t(test.dat[i,])%*%solve(s.QP)%*%test.dat[i,] 
  }
  
  FalseAlarm.Rate.S[j]=length(which(T.square.S > dist.limit))/test.n
  FalseAlarm.Rate.CC[j]=length(which(T.square.CC > dist.limit))/test.n
  FalseAlarm.Rate.QP[j]=length(which(T.square.QP > dist.limit))/test.n
}

FA.data=data.frame(FA.Rate=c(FalseAlarm.Rate.S,FalseAlarm.Rate.CC,FalseAlarm.Rate.QP),
                   method=rep(c("Sample Cov","CorpCor","QuadraticProg"),each=sim.size))
head(FA.data)

require(ggplot2)
p<-ggplot(FA.data,aes(y=FA.Rate,x=method,colour=method))+geom_boxplot()+ geom_hline(yintercept = 0.05)+
  ylab("False Alarm Rate")+ggtitle("Random Null distribution")+xlab(c("CC","QP","Sample S"))
p





#########################################
## Repeat with Block Diagonal Structure
require(spcov)

n.variables=30
p1=n.variables; mu = rep(0,p1); #sigma = Sigma.matrix3
#mu2=mu
mu2=rep(c(1,1,0,1,0),6)
Sigma.matrix3 <- diag(n.variables)
n.cliques=3
clique.size=4
BDiag<-GenerateCliquesCovariance(ncliques=n.cliques, cliquesize=clique.size, 1)$Sigma
Sigma.matrix3[1:(n.cliques*clique.size),1:(n.cliques*clique.size)] <-BDiag
alpha=0.95
dist.limit <- stats::qchisq(alpha, df = p1)  #{r=(((n-1)*p1)/(n-p1))* qf(1-p,p1,n-p1)}
sigma=Sigma.matrix3

PCA.Eigenvectors=eigen(sigma)$vectors
PCA.Eigenvalues=eigen(sigma)$value
#plot(PCA.Eigenvalues,type="b")

test.n=1000
test.dat=rmvnorm(test.n,mu2,sigma)
sim.size=200
FalseAlarm.Rate.S=FalseAlarm.Rate.CC=FalseAlarm.Rate.QP=c()
for (j in 1:sim.size){
  sample.dat = rmvnorm(400,mu ,sigma); s=cov(sample.dat)
  
  
  #Calculate shrinkage covariance
  s.CC=cov.shrink(sample.dat,verbose = FALSE)
  
  #Calcualte QP covariance
  PCA.Eigenvectors=eigen(cov(sample.dat))$vectors
  PCA.Eigenvalues=eigen(cov(sample.dat))$value
  LOO.Eigenvalues<-LOOEigen.fn(sample.dat)           ### LOO Result  
  df<-QPSolution.fn(PCA.Eigenvalues,LOO.Eigenvalues) ### QP Solution
  s.QP=CovStar.fn(Eigenvalues=df$QP.Solution,Eigenvectors=PCA.Eigenvectors)
  
  T.square.S= T.square.CC= T.square.QP=c()
  
  for (i in 1:test.n){
    T.square.S[i] = t(test.dat[i,])%*%solve(s)%*%test.dat[i,] 
    T.square.CC[i] = t(test.dat[i,])%*%solve(s.CC)%*%test.dat[i,] 
    T.square.QP[i] = t(test.dat[i,])%*%solve(s.QP)%*%test.dat[i,] 
  }
  
  FalseAlarm.Rate.S[j]=length(which(T.square.S > dist.limit))/test.n
  FalseAlarm.Rate.CC[j]=length(which(T.square.CC > dist.limit))/test.n
  FalseAlarm.Rate.QP[j]=length(which(T.square.QP > dist.limit))/test.n
}

FA.data=data.frame(FA.Rate=c(FalseAlarm.Rate.S,FalseAlarm.Rate.CC,FalseAlarm.Rate.QP),
                   method=rep(c("Sample Cov","CorpCor","QuadraticProg"),each=sim.size))
head(FA.data)

require(ggplot2)
p<-ggplot(FA.data,aes(y=FA.Rate,x=method,colour=method))+geom_boxplot()+ geom_hline(yintercept = 0.05)+
  ylab("Power/False Alarm Rate")+ggtitle("Block Diagonal Null distribution")
p

