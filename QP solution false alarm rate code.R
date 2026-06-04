#This code will test the false alarm rate for QP solution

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



###################################
######     END FUNCTIONS     ######
###################################

##Simulate Data
require(MASS)
pop.size=20000
n.variables=30

#Structure 3: Block Diagonal
Sigma.matrix3=diag(n.variables)*2
for (matrix.pos1 in 1:3){
  for (matrix.pos2 in 1:3)  Sigma.matrix3[matrix.pos1,matrix.pos2]=3
}
for (matrix.pos1 in 9:11){
  for (matrix.pos2 in 9:11)  Sigma.matrix3[matrix.pos1,matrix.pos2]=2
}
for (matrix.pos1 in 12:15){
  for (matrix.pos2 in 12:15)  Sigma.matrix3[matrix.pos1,matrix.pos2]=1
}
for (matrix.pos1 in 22:25){
  for (matrix.pos2 in 22:25)  Sigma.matrix3[matrix.pos1,matrix.pos2]=2
}



#Show the truth
#True eigenvalues
full.sim3=mvrnorm(n=pop.size, mu = rep(0,n.variables), Sigma = Sigma.matrix3, empirical=T)
True.eigenvalues3=eigen(Sigma.matrix3)$values


###################################
#Following is a quick test showing that, with eigenvalues and vectors we can recreate Sigma
#Test to see if Covstar work
samp.size=50
sample.dat=full.sim3[sample(1:pop.size,samp.size),] #Random sample from population
cov(sample.dat[,1:4])
PCA.Eigenvalues=eigen(cov(sample.dat[,1:4]))$values        ### PCA Result  
PCA.Eigenvectors=eigen(cov(sample.dat[,1:4]))$vectors
CovStar.fn(QP.solution=PCA.Eigenvalues,Eigenvectors=PCA.Eigenvectors)
###################################



###################################
#Determine efficacy usingof False alarm Rate.
#Generate a 95% tolerance interval using the different covariances (including truth)
#Sample the original distribution
#Look at the Type 1 error (False alarm) rate.

samp.size=50
sample.dat=full.sim2[sample(1:pop.size,samp.size),] #Random sample from population
PCA.Eigenvalues=princomp(sample.dat)$sdev^2        ### PCA Result  
PCA.Eigenvectors=eigen(cov(sample.dat))$vectors
LOO.Eigenvalues<-LOOEigen.fn(sample.dat)           ### LOO Result  
df<-QPSolution.fn(PCA.Eigenvalues,LOO.Eigenvalues) ### QP Solution
cov.shrunk=CovStar.fn(QP.solution=df$QP.Solution,Eigenvectors=PCA.Eigenvectors)


require(stats)
x.dat=full.sim3[sample(1:pop.size,1),]
center=colMeans(sample.dat)
mahalanobis(x.dat,center,cov.shrunk)
mahalanobis(x.dat,center,cov(sample.dat))



###################################
###################################
###################################