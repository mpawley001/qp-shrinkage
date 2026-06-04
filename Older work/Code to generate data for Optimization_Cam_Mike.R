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



#Scenario 1: No structure in the data
#Generate a population - MVN - no structure - All eigenvalues = 2
require(MASS)
pop.size=2000
n.variables=50

#Structure 1:
A <- matrix(rnorm(n.variables^2)*2-1, ncol=n.variables) 
Sigma.matrix <- t(A) %*% A

#Structure 2:
#A <- matrix(runif(n.variables^2)*2-1, ncol=n.variables) 
#Sigma.matrix <- t(A) %*% A

#Structure 3:
#Sigma.matrix=diag(n.variables)*2


#Structure 4: Block Diagonal
Sigma.matrix=diag(n.variables)*2
for (matrix.pos1 in 1:3){
  for (matrix.pos2 in 1:3)  Sigma.matrix[matrix.pos1,matrix.pos2]=3
}
for (matrix.pos1 in 9:11){
  for (matrix.pos2 in 9:11)  Sigma.matrix[matrix.pos1,matrix.pos2]=2
}
for (matrix.pos1 in 12:15){
    for (matrix.pos2 in 12:15)  Sigma.matrix[matrix.pos1,matrix.pos2]=1
}
for (matrix.pos1 in 22:25){
  for (matrix.pos2 in 22:25)  Sigma.matrix[matrix.pos1,matrix.pos2]=2
}



#True eigenvalues
full.sim=mvrnorm(n=pop.size, mu = rep(0,n.variables), Sigma = Sigma.matrix, empirical=T)
True.eigenvalues=princomp(full.sim)$sdev^2 #S Dev is the sqrt of eigenvalues

#par(mfrow=c(2,2))
for (pic in 1:6){
  #sample from the population generated in the previous chunk of code
  samp.size=300
  sample.dat=full.sim[sample(1:pop.size,samp.size),] #Random sample from population
  
  PCA.Eigenvalues=princomp(sample.dat)$sdev^2        ### PCA Result  
  LOO.Eigenvalues<-LOOEigen.fn(sample.dat)           ### LOO Result  
  df<-QPSolution.fn(PCA.Eigenvalues,LOO.Eigenvalues) ### QP Solution
  
  
  #Plot the results
  # upper.y=max(PCA.Eigenvalues,LOO.Eigenvalues,True.eigenvalues)
  # 
  # plot(df[, "PCA.Eigenvalues"], type="b",ylim=c(0,upper.y))
  # points(df[, "QPSolution"], col="blue",type="o",pch=20)
  # points(True.eigenvalues, col="darkgrey",type="l",pch=20,cex=0.8,lw=2)
  # points(df[, "LOO.EigenValues"], col="red",type="l")
  if (pic==1) All.df<-data.frame(Simulation=pic, PC.Axis=1:n.variables,df,True.eigenvalues)
  if (pic>1) All.df<-rbind(All.df,data.frame(Simulation=pic,PC.Axis=1:n.variables,df,True.eigenvalues))
}
  require(reshape2)
  thin.df<-melt(All.df,id=1:2)
  require(ggplot2)
  p<-ggplot(thin.df,aes(y=value,x=PC.Axis,col=variable))+
    geom_point(alpha = 0.8,aes(size=variable))+scale_size_manual(values=c(1.4,0,1.4,0))+
    geom_line(alpha = 0.8)+ylab("Eigenvalue")+scale_color_manual(values=c("red", "#999999","#56B4E9","black"))+
    facet_wrap(~Simulation,ncol=3,scales="free")
  p
  ###########

  ##############################################
###   Simulation checking Expected values    ###
################################################

#Create Population
n.variables=30
pop.size=2000
#Structure 1:
A <- matrix(rnorm(n.variables^2)*2-1, ncol=n.variables) 
Sigma.matrix <- t(A) %*% A
#Structure 2:
#A <- matrix(runif(n.variables^2)*2-1, ncol=n.variables) 
#Sigma.matrix <- t(A) %*% A
#Structure 3:
#Sigma.matrix=diag(n.variables)*2


#True eigenvalues
full.sim=mvrnorm(n=pop.size, mu = rep(0,n.variables), Sigma = Sigma.matrix, empirical=T)
True.eigenvalues=princomp(full.sim)$sdev^2 #S Dev is the sqrt of eigenvalues



par(mfrow=c(1,1))
sim.size=5000

PCA.results=matrix(0,sim.size,n.variables)
LOO.results=matrix(0,sim.size,n.variables)
QP.results=matrix(0,sim.size,n.variables)

for (sim in 1:sim.size){
  #Create a structure
  #Calculate the LOO result
  #Look at the average LOO for that structure

  samp.size=50
  sample.dat=full.sim[sample(1:pop.size,samp.size),] #Random sample from population
  
  PCA.Eigenvalues=princomp(sample.dat)$sdev^2        ### PCA Result  
  LOO.Eigenvalues<-LOOEigen.fn(sample.dat)           ### LOO Result  
  df<-QPSolution.fn(PCA.Eigenvalues,LOO.Eigenvalues) ### QP Solution
  
  PCA.results[sim,]=PCA.Eigenvalues
  LOO.results[sim,]=LOO.Eigenvalues
  QP.results[sim,]=df$Adjust
}
upper.y=max(True.eigenvalues,colMeans(PCA.results))
plot(True.eigenvalues, col="darkgrey",type="o",ylim=c(0,upper.y))
points(colMeans(PCA.results), type="b",ylim=c(0,upper.y))
points(colMeans(LOO.results), col="red",type="o")
points(colMeans(QP.results), pch=8, col="blue",type="o")

for (i in 1:30) 
  True.eigenvalues/colMeans(LOO.results)
