library("mvtnorm")
library(corpcor)

#This function calculates the hotelling T's  of the sample.
hotel1T2=function(mu, x, s) {  #  x is the data set, and s is the covariance of s
  m=mu #Set to   #colMeans(x)  ## sample mean vector
  n=nrow(x)    ## sample size
  d=x-m        ## difference between the data point and the  mean
  T.square=c()
  for(i in 1:n){   ## Hotelling T's for the sample here
    T.square[i]= t(d[i,])%*%solve(s)%*%d[i,] 
  }
  return(T.square)
}


# This fuction checks if the T'2 values is within the radius (r) of the multivariate sphere.
InOut <- function(x, s, p=0.05 , r = NULL){  
  ## p is the significance level, set by default to 0.05 and
  n=nrow(x) ;  p1=ncol(x)  ## dimensionality of the data

  # if r is NULL as per default, calculate it based on p
  if(is.null(r)) {r <- stats::qchisq(p, df = ncol(x))}  #{r=(((n-1)*p1)/(n-p1))* qf(1-p,p1,n-p1)}
  
  # determine if each point is inside this radius or not
  inside=length(which(hotel1T2(mu, x, s)< r))
  
  # return this logical vector
  return(inside)
}


### Example
######## Simulate over 1000 samples and find the average of the probabilities from the samples


## using usual covariance here.
p1=20; mu = rep(0,p1); sigma = diag(p1)
prob=c()
  
dat = rmvnorm(50,mu ,sigma); s=cov(dat)
test.dat=rmvnorm(1000,mu ,sigma)
for(i in 1:2000){
InOut(test.dat[1,],s, p = 0.05, r = NULL)
  
}
mean(prob)


######### using shrinkage covariance here.
prob=c()
for(i in 1:1000){
  dat1 = rmvnorm(1,mu ,sigma); s1=cov.shrink(dat1,verbose = FALSE)
  
  prob[i]= InOut(dat1,s1, p = 0.05, r = NULL)
  
}
mean(prob)




library("mvtnorm")
library(corpcor)

p1=20; mu = rep(0,p1); sigma = diag(p1)
alpha=0.95
dist.limit <- stats::qchisq(alpha, df = p1)  #{r=(((n-1)*p1)/(n-p1))* qf(1-p,p1,n-p1)}

test.n=1000
test.dat=rmvnorm(test.n,mu ,sigma)


sample.dat = rmvnorm(50,mu ,sigma); s=cov(sample.dat)

T.square=c()
for (i in 1:test.n){
  T.square[i] = t(test.dat[i,])%*%solve(s)%*%test.dat[i,] 
}

FalseAlarm.Rate=length(which(T.square > dist.limit))/test.n
FalseAlarm.Rate #Proportion of the test data that are flagged as an outlier

#Now try with shrinkage covariance
s1=cov.shrink(sample.dat,verbose = FALSE)

for (i in 1:test.n){
  T.square[i] = t(test.dat[i,])%*%solve(s1)%*%test.dat[i,] 
}

FalseAlarm.Rate=length(which(T.square > dist.limit))/test.n
FalseAlarm.Rate #Proportion of the test data that are flagged as an outlier

