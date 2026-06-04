#Code for Cam to run if he wants to generate his own examples:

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



#########################################################
########### MIKE's LP L1 solution
LPSolution.fn<-function(PCA.Eigenvalues,LOO.Eigenvalues){
  library(linprog)
  #df = read.csv("NoStructure.csv")
  df<-data.frame(PCA.Eigenvalues,LOO.Eigenvalues)
  n = dim(df)[1]
  cvec = c(rep.int(0, 2 * n), rep.int(1, n))
  Amat = matrix(0, n - 1 + 2 * n, 3 * n)
  diag(Amat[1:(n - 1), 1:n]) = 1
  diag(Amat[1:(n - 1), 2:n]) = -1
  diag(Amat[1:(n - 1), (n + 1):(2 * n)]) = -1
  diag(Amat[1:(n - 1), (n + 2):(2 * n)]) = 1
  diag(Amat[n:(n - 1 + n), (2 * n + 1):(3 * n)]) = 1
  diag(Amat[(n - 1 + n + 1):(n - 1 + 2 * n), (2 * n + 1):(3 * n)]) = 1
  diag(Amat[n:(n - 1 + n), 1:n]) = 1
  diag(Amat[(n - 1 + n + 1):(n - 1 + 2 * n), 1:n]) = -1
  diag(Amat[n:(n - 1 + n), (n + 1):(2 * n)]) = -1
  diag(Amat[(n - 1 + n + 1):(n - 1 + 2 * n), (n + 1):(2 * n)]) = 1
  
  bvec = c(df[2:n,"PCA.Eigenvalues"] - df[1:(n-1), "PCA.Eigenvalues"],
           df[,"LOO.Eigenvalues"] - df[,"PCA.Eigenvalues"],
           df[,"PCA.Eigenvalues"] - df[,"LOO.Eigenvalues"])
  
  sol = solveLP(cvec,bvec,Amat,const.dir=rep(">=", length(bvec)))
  df$Adjust = df[, "PCA.Eigenvalues"] + sol$solution[1:n] - sol$solution[(n + 1):(2 * n)]
  return(df)
}
#########################################################



#########################################################
### Ledoit Wolf solution
LWSolution.fn<-function(sample.dat){
  require(corpcor)
  LW<-cov.shrink(sample.dat,verbose = F)
  return(eigen(LW)$values)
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



#Scenario 1: No structure in the data
#Generate a population - MVN - no structure - All eigenvalues = 2
require(MASS)
pop.size=20000
n.variables=30

#Structure 1:
Sigma.matrix1=diag(n.variables)*5

#Structure 2:
A <- matrix(runif(n.variables^2)*2-1, ncol=n.variables) 
Sigma.matrix2 <- t(A) %*% A

#Structure 2:
#A <- matrix(runif(n.variables^2)*2-1, ncol=n.variables) 
#Sigma.matrix <- t(A) %*% A

#Structure 3: Block Diagonal
# Sigma.matrix3=diag(n.variables)*2
# for (matrix.pos1 in 1:3){
#   for (matrix.pos2 in 1:3)  Sigma.matrix3[matrix.pos1,matrix.pos2]=3
# }
# for (matrix.pos1 in 9:11){
#   for (matrix.pos2 in 9:11)  Sigma.matrix3[matrix.pos1,matrix.pos2]=2
# }
# for (matrix.pos1 in 12:15){
#   for (matrix.pos2 in 12:15)  Sigma.matrix3[matrix.pos1,matrix.pos2]=1
# }
# for (matrix.pos1 in 22:25){
#   for (matrix.pos2 in 22:25)  Sigma.matrix3[matrix.pos1,matrix.pos2]=2
# }
Sigma.matrix3 <- diag(n.variables)
n.cliques=3
clique.size=4
BDiag<-GenerateCliquesCovariance(ncliques=n.cliques, cliquesize=clique.size, 1)$Sigma
Sigma.matrix3[1:(n.cliques*clique.size),1:(n.cliques*clique.size)] <-BDiag


#Show the truth
#True eigenvalues
full.sim1=mvrnorm(n=pop.size, mu = rep(0,n.variables), Sigma = Sigma.matrix1, empirical=T)
full.sim2=mvrnorm(n=pop.size, mu = rep(0,n.variables), Sigma = Sigma.matrix2, empirical=T)
full.sim3=mvrnorm(n=pop.size, mu = rep(0,dim(Sigma.matrix3)[2]), Sigma = Sigma.matrix3, empirical=T)

# True.eigenvalues1.p=princomp(full.sim1)$sdev^2
# True.eigenvalues2.p=princomp(full.sim2)$sdev^2 
# True.eigenvalues3.p=princomp(full.sim3)$sdev^2 

True.eigenvalues1=eigen(Sigma.matrix1)$values
True.eigenvalues2=eigen(Sigma.matrix2)$values
True.eigenvalues3=eigen(Sigma.matrix3)$values

# head(True.eigenvalues1);head(True.eigenvalues1e)
# head(True.eigenvalues2);head(True.eigenvalues2e)
# head(True.eigenvalues3);head(True.eigenvalues3e)



###################################
### QP Results - 6 realizations ###
###################################
#No structure
for (pic in 1:6){
  #sample from the population generated in the previous chunk of code
  samp.size=50
  sample.dat=full.sim1[sample(1:pop.size,samp.size),] #Random sample from population
  
  PCA.Eigenvalues=princomp(sample.dat)$sdev^2        ### PCA Result  
  LOO.Eigenvalues<-LOOEigen.fn(sample.dat)           ### LOO Result  
  df<-QPSolution.fn(PCA.Eigenvalues,LOO.Eigenvalues) ### QP Solution
  df2<-LPSolution.fn(PCA.Eigenvalues,LOO.Eigenvalues) ### QP Solution
  LW.Eigenvalues<-LWSolution.fn(sample.dat)
  if (pic==1) All.df<-data.frame(Simulation=pic, PC.Axis=1:n.variables,df,df2$Adjust, True.eigenvalues1,LW.Eigenvalues)
  if (pic>1) All.df<-rbind(All.df,data.frame(Simulation=pic,PC.Axis=1:n.variables,df,df2$Adjust, True.eigenvalues1,LW.Eigenvalues))
}
  require(reshape2)
  thin.df<-melt(All.df,id=1:2)
  require(ggplot2)
  p<-ggplot(thin.df,aes(y=value,x=PC.Axis,col=variable))+ggtitle("No Structure")+
    geom_point(alpha = 0.8,aes(size=variable))+scale_size_manual(values=c(1.4,0,1.4,0,1,1))+
    geom_line(alpha = 0.8)+ylab("Eigenvalue")+scale_color_manual(values=c("red", "#999999","#56B4E9","black","green","blue"))+
    facet_wrap(~Simulation,ncol=3,scales="free")
  p

  #Block diagonal
  for (pic in 1:6){
    #sample from the population generated in the previous chunk of code
    samp.size=200
    sample.dat=full.sim3[sample(1:pop.size,samp.size),] #Random sample from population
    
    PCA.Eigenvalues=princomp(sample.dat)$sdev^2        ### PCA Result  
    LOO.Eigenvalues<-LOOEigen.fn(sample.dat)           ### LOO Result  
    df<-QPSolution.fn(PCA.Eigenvalues,LOO.Eigenvalues) ### QP Solution
    df2<-LPSolution.fn(PCA.Eigenvalues,LOO.Eigenvalues) ### QP Solution
    LW.Eigenvalues<-LWSolution.fn(sample.dat)
    if (pic==1) All.df<-data.frame(Simulation=pic, PC.Axis=1:n.variables,QP.Solution=df$QP.Solution,LP.Solution=df2$Adjust, True.eigenvalues3,LW.Eigenvalues)
    if (pic>1) All.df<-rbind(All.df,data.frame(Simulation=pic,PC.Axis=1:n.variables,QP.Solution=df$QP.Solution,LP.Solution=df2$Adjust, True.eigenvalues3,LW.Eigenvalues))
  }
  require(reshape2)
  thin.df<-melt(All.df,id=1:2)
  require(ggplot2)
  p<-ggplot(thin.df,aes(y=value,x=PC.Axis,col=variable))+ggtitle("Block Diagonal")+
    geom_point(alpha = 0.8,aes(size=variable))+scale_size_manual(values=c(1.4,0,1.4,0,1,1))+
    geom_line(alpha = 0.8)+ylab("Eigenvalue")+scale_color_manual(values=c("red", "#999999","#56B4E9","black","green","blue"))+
    facet_wrap(~Simulation,ncol=3,scales="free")
  p
  
  #Random Uniform
  for (pic in 1:6){
    #sample from the population generated in the previous chunk of code
    samp.size=50
    sample.dat=full.sim2[sample(1:pop.size,samp.size),] #Random sample from population
    
    PCA.Eigenvalues=princomp(sample.dat)$sdev^2        ### PCA Result  
    LOO.Eigenvalues<-LOOEigen.fn(sample.dat)           ### LOO Result  
    df<-QPSolution.fn(PCA.Eigenvalues,LOO.Eigenvalues) ### QP Solution
    df2<-LPSolution.fn(PCA.Eigenvalues,LOO.Eigenvalues) ### LP Solution
    LW.Eigenvalues<-LWSolution.fn(sample.dat)
    if (pic==1) All.df<-data.frame(Simulation=pic, PC.Axis=1:n.variables,df,L1Norm=df2$Adjust, True.eigenvalues2,LW.Eigenvalues)
    if (pic>1) All.df<-rbind(All.df,data.frame(Simulation=pic,PC.Axis=1:n.variables,df,L1Norm=df2$Adjust, True.eigenvalues2,LW.Eigenvalues))
  }
  require(reshape2)
  thin.df<-melt(All.df,id=1:2)
  require(ggplot2)
  p<-ggplot(thin.df,aes(y=value,x=PC.Axis,col=variable))+ggtitle("Random Uniform")+
    geom_point(alpha = 0.8,aes(size=variable))+scale_size_manual(values=c(1.4,0,1.4,1,1,1))+
    geom_line(alpha = 0.8)+ylab("Eigenvalue")+scale_color_manual(values=c("forestgreen", "#999999","#56B4E9","black","red","blue"))+
    facet_wrap(~Simulation,ncol=3,scales="free")
  p
###################################
  
  
  
  
###################################
###################################
###################################
#Determine efficacy usingof False alarm Rate.
#Generate a 95% tolerance interval using the different covariances (including truth)
#Sample the original distribution
#Look at the Type 1 error (False alarm) rate.

samp.size=50
sample.dat=full.sim3[sample(1:pop.size,samp.size),] #Random sample from population
PCA.Eigenvalues=princomp(sample.dat)$sdev^2        ### PCA Result  
LOO.Eigenvalues<-LOOEigen.fn(sample.dat)           ### LOO Result  
df<-QPSolution.fn(PCA.Eigenvalues,LOO.Eigenvalues) ### QP Solution

CovStar.fn(QP.solution=df$QP.Solution,Eigenvectors=PCA.Eigenvectors)


CovStar.fn<-function(Eigenvalues=QP.solution,Eigenvectors){
  d.lambda<-diag(Eigenvalues)
  e.v<-Eigenvectors
  Covstar<-e.v%*%d.lambda%*%t(e.v)
  return(Covstar)
}
###################################
###################################
###################################

  
  
  
  
  
################################################
###   Simulation checking Expected values    ###
### COMPARES WITH Ledoit Wolf                ###
################################################

#No structure
samp.size=50
sim.size=500
PCA.resultsP=PCA.resultsE=LOO.results=QP.results=LW.results=matrix(0,sim.size,n.variables)
    
for (sim in 1:sim.size){
  #Create a structure
  #Calculate the LOO result
  #Look at the average LOO for that structure
  sample.dat=full.sim1[sample(1:pop.size,samp.size),] #Random sample from population
  PCA.EigenvaluesP=princomp(sample.dat)$sdev^2        ### PCA Result  
  PCA.EigenvaluesE=eigen(cov(sample.dat))$values        ### PCA Result  
  LOO.Eigenvalues<-LOOEigen.fn(sample.dat)           ### LOO Result  
  
  PCA.resultsP[sim,]=PCA.EigenvaluesP        ### PCA Result  
  PCA.resultsE[sim,]=PCA.EigenvaluesE        ### PCA Result  
  LOO.results[sim,]=LOO.Eigenvalues        ### LOO Result  
  df<-QPSolution.fn(PCA.EigenvaluesE,LOO.Eigenvalues) ### QP Solution
  QP.results[sim,]=df$QP.Solution
  LW.results[sim,]<-LWSolution.fn(sample.dat)
}

temp.df<-data.frame(PC.Axis=rep(1:n.variables,each=sim.size), method= c(rep("PCAP",sim.size*n.variables),rep("PCAE",sim.size*n.variables),rep("LOO",sim.size*n.variables),rep("QP",sim.size*n.variables),rep("LW",sim.size*n.variables)), Eigenvalue=c(PCA.resultsP,PCA.resultsE,LOO.results,QP.results, LW.results))
temp2.df<-data.frame(PC.Axis=1:n.variables,True.eigenvalue=True.eigenvalues1)

pd <- position_dodge(width = 0.3)
p<- ggplot(temp.df, aes(x=PC.Axis, y=Eigenvalue,col=method) ) + ggtitle("No structure") +stat_summary(fun.y = 'mean', geom = 'point',position=pd)+theme_bw()+
  stat_summary(data = temp.df, fun.y = mean,alpha=0.95,position=pd,
               fun.ymin = function(y) mean(y) - sd(y), 
               fun.ymax = function(y) mean(y) + sd(y), 
               geom ="pointrange",size=0.6)+
  stat_summary(data = temp.df, fun.y = mean,position=pd,
               fun.ymin = function(y) mean(y) - sd(y), 
               fun.ymax = function(y) mean(y) + sd(y), 
               geom ="line") 
q<-geom_line(data=temp2.df,aes(y=True.eigenvalue,x=PC.Axis,col="Truth"),colour="black",alpha=0.85,size=1)
p+q

#####
#Random Uniform structure
samp.size=500
sim.size=500
PCA.resultsP=PCA.resultsE=LOO.results=QP.results=LW.results=matrix(0,sim.size,n.variables)

for (sim in 1:sim.size){
  sample.dat=full.sim2[sample(1:pop.size,samp.size),] #Random sample from population
  PCA.EigenvaluesP=princomp(sample.dat)$sdev^2        ### PCA Result  
  PCA.EigenvaluesE=eigen(cov(sample.dat))$values        ### PCA Result  
  LOO.Eigenvalues<-LOOEigen.fn(sample.dat)           ### LOO Result  
  
  PCA.resultsP[sim,]=PCA.EigenvaluesP        ### PCA Result  
  PCA.resultsE[sim,]=PCA.EigenvaluesE        ### PCA Result  
  LOO.results[sim,]=LOO.Eigenvalues        ### LOO Result  
  df<-QPSolution.fn(PCA.EigenvaluesE,LOO.Eigenvalues) ### QP Solution
  QP.results[sim,]=df$QP.Solution
  LW.results[sim,]<-LWSolution.fn(sample.dat)
}


temp.df<-data.frame(PC.Axis=rep(1:n.variables,each=sim.size), method= c(rep("PCAP",sim.size*n.variables),rep("PCAE",sim.size*n.variables),rep("LOO",sim.size*n.variables),rep("QP",sim.size*n.variables),rep("LW",sim.size*n.variables)), Eigenvalue=c(PCA.resultsP,PCA.resultsE,LOO.results,QP.results, LW.results))
temp2.df<-data.frame(PC.Axis=1:n.variables,True.eigenvalue=True.eigenvalues1)

pd <- position_dodge(width = 0.3)

p<- ggplot(temp.df, aes(x=PC.Axis, y=Eigenvalue,col=method) ) + ggtitle ("Random Uniform Structure")+ stat_summary(fun.y = 'mean', geom = 'point',position=pd)+theme_bw()+
  stat_summary(data = temp.df, fun.y = mean,alpha=0.95,position=pd,
               fun.ymin = function(y) mean(y) - sd(y), 
               fun.ymax = function(y) mean(y) + sd(y), 
               geom ="pointrange",size=0.6)+
  stat_summary(data = temp.df, fun.y = mean,position=pd,
               fun.ymin = function(y) mean(y) - sd(y), 
               fun.ymax = function(y) mean(y) + sd(y), 
               geom ="line") 
q<-geom_line(data=temp2.df,aes(y=True.eigenvalues2,x=PC.Axis,col="Truth"),colour="black",alpha=0.85,size=1)
p+q


#####
#Block Diagonal  structure
samp.size=500
sim.size=1000
PCA.results=LW.results=LOO.results=QP.results=matrix(0,sim.size,n.variables)

for (sim in 1:sim.size){
  sample.dat=full.sim3[sample(1:pop.size,samp.size),] #Random sample from population
  PCA.Eigenvalues=princomp(sample.dat)$sdev^2        ### PCA Result  
  LOO.Eigenvalues<-LOOEigen.fn(sample.dat)           ### LOO Result  
  
  PCA.results[sim,]=PCA.Eigenvalues        ### PCA Result  
  LOO.results[sim,]=LOO.Eigenvalues        ### LOO Result  
  df<-QPSolution.fn(PCA.Eigenvalues,LOO.Eigenvalues) ### QP Solution
  QP.results[sim,]=df$QP.Solution
  LW.results[sim,]<-LWSolution.fn(sample.dat)
}

Exp.PCA=colMeans(PCA.results)
Exp.LOO=colMeans(LOO.results)
Exp.QP=colMeans(QP.results)
Exp.LW=colMeans(LW.results)

temp.df<-data.frame(PC.Axis=rep(1:n.variables,each=sim.size), method= c(rep("PCA",sim.size*n.variables),rep("LOO",sim.size*n.variables),rep("QP",sim.size*n.variables),rep("LW",sim.size*n.variables)), Eigenvalue=c(PCA.results,LOO.results,QP.results,LW.results))
temp2.df<-data.frame(PC.Axis=1:n.variables,True.eigenvalue=True.eigenvalues3)

pd <- position_dodge(width = 0.3)
p<- ggplot(temp.df, aes(x=PC.Axis, y=Eigenvalue,col=method) ) + ggtitle ("Block Diagonal")+ stat_summary(fun.y = 'mean', geom = 'point',position=pd)+theme_bw()+
  stat_summary(data = temp.df, fun.y = mean,alpha=0.95,position=pd,
               fun.ymin = function(y) mean(y) - sd(y), 
               fun.ymax = function(y) mean(y) + sd(y), 
               geom ="pointrange",size=0.6)+
              stat_summary(data = temp.df, fun.y = mean,position=pd,
               fun.ymin = function(y) mean(y) - sd(y), 
               fun.ymax = function(y) mean(y) + sd(y), 
               geom ="line") 
q<-geom_line(data=temp2.df,aes(y=True.eigenvalues3,x=PC.Axis,col="Truth"),colour="black",alpha=0.85,size=1)
p+q
#####






######################################
###   Dimensionality estimation    ###
###   Via axis stability           ###
######################################
#Consider the variation in the eigenvector from the n LOO estiamtes
#See if that equates to true dimensionality
require(MASS)
pop.size=20000
n.variables=25


#Structure 1: Block Diagonal
Sigma.matrix3=diag(n.variables)*1
for (matrix.pos1 in 1:3){
  for (matrix.pos2 in 1:3)  Sigma.matrix3[matrix.pos1,matrix.pos2]=1
}
for (matrix.pos1 in 5:8){
  for (matrix.pos2 in 5:8)  Sigma.matrix3[matrix.pos1,matrix.pos2]=0.6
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

full.sim3=mvrnorm(n=pop.size, mu = rep(0,n.variables), Sigma = Sigma.matrix3, empirical=T)
sample.dat=full.sim3[sample(1:pop.size,samp.size),] #Random sample from population

#########################################################
###Leave-One-Out [LOO]  algorithm function
### Reads in sample data
### Outputs normed LOO EigenVECTORS
#########################################################
LOOEigenVec.fn<-function(sample.dat){
  ### Proposed Solution: 
  #* Leave-One-Out data point (i) from sample data,
  #* Create PCA using the n-1 data.
  #* Project the ith datapoint into the PCA
  #* Use the variance of the projected points along the PCA axes as the eigenvalues
  #These project points are independent of the chosen axes, so their variances should not reflect the 'monotonic bias' introduced by the PCA.#########################################################
  samp.size=dim(sample.dat)[1]
  n.variables=dim(sample.dat)[2]
  Eig.list=list()
  for (i in 1:samp.size){#
    LOO.dat=sample.dat[-i,]  #Leave-One-Out data from sample
    LOO.EigenVec=eigen(cov(LOO.dat))$vectors #Get the eigenvector from the PCA
    Eig.list[[i]]=LOO.EigenVec
  }
  for (i in 1:n.variables){
    PC.i<-lapply(Eig.list, function(x) x[,i])
    temp <- data.frame(matrix(unlist(PC.i), ncol = n.variables, byrow = T))
    names(temp)=paste0("Var",1:n.variables)
    if (i==1) PC.df<-data.frame(EigenVectr=i,LOO.samp=1:samp.size,temp)
    if (i>1) PC.df<-rbind(PC.df,data.frame(EigenVectr=i,LOO.samp=1:samp.size,temp))
  }
  return(PC.df)
}
#########################################################

mydata<-LOOEigenVec.fn(sample.dat)
mydata=abs(mydata)
# d <- dist(mydata[3:ncol(mydata)]) # euclidean distances between the rows
# fit <- cmdscale(d,eig=TRUE, k=2) # k is the number of dim
# fit # view results
# 
# # plot solution 
# x <- fit$points[,1]
# y <- fit$points[,2]
# plot(x, y, xlab="Coordinate 1", ylab="Coordinate 2", 
#      main="Metric	MDS",	type="n")
# text(x, y, labels = mydata$EigenVectr, col = mydata$EigenVectr, cex=.7)
# 

#Calculate the Sums Of Squares for the n eigenvectors
for (i in 1:10){
  sample.dat=full.sim3[sample(1:pop.size,samp.size),] #Random sample from population
  mydata<-LOOEigenVec.fn(sample.dat)
  mydata=abs(mydata)
  Eig.ssq=1:max(mydata$EigenVectr)
  for (eig in 1:max(mydata$EigenVectr) ){
    Eig.dat=mydata[which(mydata$EigenVectr==eig),3:dim(mydata)[2]]
    Eig.ssq[eig]=sum((Eig.dat-colMeans(Eig.dat))^2)
  }
#  Eig.ssq
  if (i==1) plot(Eig.ssq,type="l",ylim=c(0,80),ylab="SSq of the LOO Eigenvectors",xlab="Eigenvector")
  if (i>1) points (Eig.ssq,type="l",col=i)
  points(eigen(cov(sample.dat))$values*10,type="l",col=i)
}








# #Recreate the covariance matrix from the eigenvalues & eigen-vectors
# samp.size=50
# sample.dat=full.sim3[sample(1:pop.size,samp.size),] #Random sample from population
# 
# PCA.Eigenvalues=eigen(cov(sample.dat))$values        ### PCA Result  
# PCA.Eigenvectors=eigen(cov(sample.dat))$vectors
# LOO.Eigenvalues<-LOOEigen.fn(sample.dat)           ### LOO Result  
# df<-QPSolution.fn(PCA.Eigenvalues,LOO.Eigenvalues) ### QP Solution
# df$QP.Solution
# 
# cov(sample.dat)
# CovStar.fn(QP.solution=df$QP.Solution,Eigenvectors=PCA.Eigenvectors)
# 
# d.lambda<-diag(df$QP.Solution)
# e.v<-PCA.Eigenvectors
# which(abs(e.v%*%d.lambda%*%t(e.v))<0.001)
#Doesn't appear to make a particularly sparse solution


#Test to see if Covstar work
cov(sample.dat[,1:4])
PCA.Eigenvalues=eigen(cov(sample.dat[,1:4]))$values        ### PCA Result  
PCA.Eigenvectors=eigen(cov(sample.dat[,1:4]))$vectors
CovStar.fn(QP.solution=PCA.Eigenvalues,Eigenvectors=PCA.Eigenvectors)
#Seems to reconstitue the covariance matrix

# ################
# # Plot the truth
# temp.df<-data.frame(PC.Axis=rep(1:n.variables,3), structure=c(rep("No structure",n.variables),rep("Uniform",n.variables),rep("Block",n.variables)),
#                     eigenvalue=c(True.eigenvalues1,True.eigenvalues2,True.eigenvalues3))
# #head(temp.df)
# require(ggplot2)
# p<-ggplot(temp.df,aes(y=eigenvalue,x=PC.Axis,col=structure))+geom_point(size=2)+geom_line()
# p  
# ################



# ###################################
# ## LOO results - Show how LOO works
# ###################################
# #1No structure
# samp.size=50
# sample.dat=full.sim1[sample(1:pop.size,samp.size),] #Random sample from population
# PCA.Eigenvalues=princomp(sample.dat)$sdev^2        ### PCA Result  
# LOO.Eigenvalues<-LOOEigen.fn(sample.dat)           ### LOO Result  
# NS.df<-data.frame(Samp.size=samp.size, PC.Axis=1:n.variables,PCA.Eigenvalues,LOO.Eigenvalues,True.eigenvalues1)
# 
# samp.size=300
# sample.dat=full.sim1[sample(1:pop.size,samp.size),] #Random sample from population
# PCA.Eigenvalues=princomp(sample.dat)$sdev^2        ### PCA Result  
# LOO.Eigenvalues<-LOOEigen.fn(sample.dat)           ### LOO Result  
# NS2.df<-data.frame(Samp.size=samp.size, PC.Axis=1:n.variables,PCA.Eigenvalues,LOO.Eigenvalues,True.eigenvalues1)
# 
# samp.size=1000
# sample.dat=full.sim1[sample(1:pop.size,samp.size),] #Random sample from population
# PCA.Eigenvalues=princomp(sample.dat)$sdev^2        ### PCA Result  
# LOO.Eigenvalues<-LOOEigen.fn(sample.dat)           ### LOO Result  
# NS3.df<-data.frame(Samp.size=samp.size, PC.Axis=1:n.variables,PCA.Eigenvalues,LOO.Eigenvalues,True.eigenvalues1)
# 
# NS4.df=rbind(NS.df,NS2.df,NS3.df)
# 
# require(reshape2)
# thinNS.df<-melt(NS4.df,id=1:2)
# p<-ggplot(thinNS.df,aes(y=value,x=PC.Axis,col=variable))+ggtitle("No structure")+
#   geom_point(alpha = 0.8)+scale_size_manual(values=c(1.4,0,0))+
#   geom_line(alpha = 0.8)+ylab("Eigenvalue")+scale_color_manual(values=c("red", "#999999","black"))+
#   facet_wrap(~Samp.size,ncol=3)
# p
# 
# #2 Block diagonal
# samp.size=50
# sample.dat=full.sim3[sample(1:pop.size,samp.size),] #Random sample from population
# PCA.Eigenvalues=princomp(sample.dat)$sdev^2        ### PCA Result  
# LOO.Eigenvalues<-LOOEigen.fn(sample.dat)           ### LOO Result  
# BD.df<-data.frame(Samp.size=samp.size, PC.Axis=1:n.variables,PCA.Eigenvalues,LOO.Eigenvalues,True.eigenvalues3)
# 
# samp.size=300
# sample.dat=full.sim3[sample(1:pop.size,samp.size),] #Random sample from population
# PCA.Eigenvalues=princomp(sample.dat)$sdev^2        ### PCA Result  
# LOO.Eigenvalues<-LOOEigen.fn(sample.dat)           ### LOO Result  
# BD2.df<-data.frame(Samp.size=samp.size, PC.Axis=1:n.variables,PCA.Eigenvalues,LOO.Eigenvalues,True.eigenvalues3)
# 
# samp.size=1000
# sample.dat=full.sim3[sample(1:pop.size,samp.size),] #Random sample from population
# PCA.Eigenvalues=princomp(sample.dat)$sdev^2        ### PCA Result  
# LOO.Eigenvalues<-LOOEigen.fn(sample.dat)           ### LOO Result  
# BD3.df<-data.frame(Samp.size=samp.size, PC.Axis=1:n.variables,PCA.Eigenvalues,LOO.Eigenvalues,True.eigenvalues3)
# 
# BD4.df=rbind(BD.df,BD2.df,BD3.df)
# 
# require(reshape2)
# thinBD4.df<-melt(BD4.df,id=1:2)
# p<-ggplot(thinBD4.df,aes(y=value,x=PC.Axis,col=variable))+ggtitle("Block Diagonal structure")+
#   geom_point(alpha = 0.8)+scale_size_manual(values=c(1.4,0,0))+
#   geom_line(alpha = 0.8)+ylab("Eigenvalue")+scale_color_manual(values=c("red", "#999999","black"))+
#   facet_wrap(~Samp.size,ncol=3)
# p
# 
# #3 Random Uniform
# samp.size=500
# sample.dat=full.sim2[sample(1:pop.size,samp.size),] #Random sample from population
# PCA.Eigenvalues=princomp(sample.dat)$sdev^2        ### PCA Result  
# LOO.Eigenvalues<-LOOEigen.fn(sample.dat)           ### LOO Result  
# RSt.df<-data.frame(Samp.size=samp.size, PC.Axis=1:n.variables,PCA.Eigenvalues,LOO.Eigenvalues,True.eigenvalues2)
# 
# samp.size=300
# sample.dat=full.sim2[sample(1:pop.size,samp.size),] #Random sample from population
# PCA.Eigenvalues=princomp(sample.dat)$sdev^2        ### PCA Result  
# LOO.Eigenvalues<-LOOEigen.fn(sample.dat)           ### LOO Result  
# RSt2.df<-data.frame(Samp.size=samp.size, PC.Axis=1:n.variables,PCA.Eigenvalues,LOO.Eigenvalues,True.eigenvalues2)
# 
# samp.size=1000
# sample.dat=full.sim2[sample(1:pop.size,samp.size),] #Random sample from population
# PCA.Eigenvalues=princomp(sample.dat)$sdev^2        ### PCA Result  
# LOO.Eigenvalues<-LOOEigen.fn(sample.dat)           ### LOO Result  
# RSt3.df<-data.frame(Samp.size=samp.size, PC.Axis=1:n.variables,PCA.Eigenvalues,LOO.Eigenvalues,True.eigenvalues2)
# 
# RSt4.df=rbind(RSt.df,RSt2.df,RSt3.df)
# 
# require(reshape2)
# thinNS.df<-melt(RSt4.df,id=1:2)
# p<-ggplot(thinNS.df,aes(y=value,x=PC.Axis,col=variable))+ggtitle("Random structure")+
#   geom_point(alpha = 0.8)+scale_size_manual(values=c(1.4,0,0))+
#   geom_line(alpha = 0.8)+ylab("Eigenvalue")+scale_color_manual(values=c("red", "#999999","black"))+
#   facet_wrap(~Samp.size,ncol=3)
# p
# ###End LOO results
# ###################################

