#create some data#
require(MASS)
data(iris)
dat=iris[1:99,1:4]
colMeans(dat)
x.dat=iris[100,1:4]
Cov.dat<-cov(dat)
InvCov.dat<-solve(cov.dat)
x.dat<-as.matrix(x.dat)
x.dat%*%t(x.dat)
x.dat%*%InvCov.dat%*%colMeans(dat[1:50,1:4])

x.dat%*%InvCov.dat%*%colMeans(dat[51:99,1:4])

x.dat%*%InvCov.dat


#########################################################
### Mat LDA - given n datapoints and covariance matrix
### Outputs the chosen class in LOO classification
LDA.fn<-function(dat,cov.mat){
  for i in 1:nrow(dat){
    dat.i<-dat[-i,]
    #Get the class centroids
    
  }
  
  G.func<-
}
#########################################################


#Calculate Mahalanobis distance
center=c(0,0,0)
x=c(2,2,3)
dat=iris
cov=cov(dat[,1:3])
require(stats)
mahalanobis(x, center, cov)
