setwd("D:\\Dropbox\\Uni Work\\Massey Work\\MU Research\\QP Shrinkage")


# FULL DATA ANALYSES
dat<-read.csv("Marco Data_FULL.csv")
lda.dat<-dat[,-c(1:3,5)]
data2 <- lda.dat[-c(21,46),]

dim(lda.dat)
#[1]   69 2229
#Too many variables to do straight LDA - try Ledoit Wolf shrinkage ###
#mod.lda<-lda(as.factor(OA) ~ .,data=lda.dat,CV = TRUE)

require(sda)
class.column=1

sda.fit = sda(as.matrix(lda.dat[,-class.column]), as.matrix(lda.dat[,class.column],verbose=F))
sda.fit

sda.list=list()
for (i in 1:69){
   sda.fit = sda(as.matrix(lda.dat[-i,-class.column]), as.matrix(lda.dat[-i,class.column]),verbose=F)
   sda.list[[i]] = predict(sda.fit, as.matrix(lda.dat[i,-class.column]),verbose=F) # using all features
}

predicted.sda<-1:69
for (i in 1:69)  predicted.sda[i]<-as.numeric(sda.list[[i]]$class)

#Predictions come out as 1 or 2
predicted.sda<-predicted.sda-1

ct <- table(lda.dat$OA, predicted.sda)
sum(diag(ct))/sum(ct)
#[1] 0.6811594


#Try ranking variables
sda.rank = sda.ranking(as.matrix(lda.dat[,-1]),
                       as.matrix(dat.class,verbose=F),ranking.score="avg",lambda.freqs=0)
est.numFeatures=sum(sda.rank[,"HC"] < 0.8) 
sda.rankvars=sda.rank[1:est.numFeatures]
results.vec<-1:18
for (i in 1:65){
   #   dat.rank<-data.frame(dat.class,dat.all[row.names(sda.rank)[1:i]])
   dat.rank<-data.frame(dat.class,lda.dat[row.names(sda.rank)[1:i]])
   mod.lda<-lda(dat.class ~ .,dat=dat.rank,CV=T)
   ct <- table(dat.class, mod.lda$class)
   results.vec[i]<-sum(diag(ct))/sum(ct)
}

#Max value appears around i=37
dat.rank<-data.frame(dat.class,lda.dat[row.names(sda.rank)[1:i]])
mod.lda<-lda(dat.class ~ .,dat=dat.rank[,-c(2:35)],CV=T)
ct <- table(dat.class, mod.lda$class)
sum(diag(ct))/sum(ct)





#### Using PCA data
dat1<-read.csv("multivariableRegressionDataAgeRestrictedBMIRestricted.csv")
dat2=dat1[-c(21,46),]
dat.class<-dat2$OA
dat2=dat2[,-c(1,2,3)]
#dat2<-dat1[,c(4,5,6,7,9,13,14)]
require(MASS)
mod.lda<-lda(as.factor(OA) ~ .,data=dat2,CV = TRUE)

ct <- table(dat2$OA, mod.lda$class)
sum(diag(ct))/sum(ct)
#.597
######

#Try Standard LDA with standardized data
library(psycho)
library(tidyverse)

z_dat2 <- dat2[,-1] %>% psycho::standardize() 
lda.dat<-data.frame(OA=dat2$OA,z_dat2)
require(MASS)
mod.lda<-lda(as.factor(OA) ~ .,data=lda.dat,CV = TRUE)
ct <- table(lda.dat$OA, mod.lda$class)
sum(diag(ct))/sum(ct)
#.597
######


### Trying a shrinkage method - Ledoit Wolf ###
nobs=nrow(dat2)
require(sda)
class.column=1
sda.fit = sda(as.matrix(z_dat2), as.matrix(dat.class,verbose=F))
sda.list=list()
for (i in 1:nobs){
  sda.fit = sda(as.matrix(z_dat2[-i,]), as.matrix(dat.class[-i]),verbose=F)
  sda.list[[i]] = predict(sda.fit, as.matrix(dat2[i,-class.column]),verbose=F) # using all features
}

predicted.sda<-1:nobs
for (i in 1:nobs)  predicted.sda[i]<-as.numeric(sda.list[[i]]$class)

predicted.sda<-predicted.sda-1
ct <- table(dat2$OA, predicted.sda)
sum(diag(ct))/sum(ct)
#.656
#.582 with 2 obs missing

#############
### Trying CAT ranking of the many modes
#Try on the raw data
dat.all<-z_dat2
#dat.class<-dat[,4]
sda.rank = sda.ranking(as.matrix(z_dat2),as.matrix(dat.class,verbose=F),ranking.score="avg",lambda.freqs=0)
 est.numFeatures=sum(sda.rank[,"HC"] < 0.8) 
 sda.rankvars=sda.rank[1:est.numFeatures]
 results.vec<-1:18
 for (i in 1:18){
#   dat.rank<-data.frame(dat.class,dat.all[row.names(sda.rank)[1:i]])
   dat.rank<-data.frame(dat.class,dat.all[row.names(sda.rank)[1:i]])
   mod.lda<-lda(dat.class ~ .,dat=dat.rank,CV=T)
   ct <- table(dat.class, mod.lda$class)
   results.vec[i]<-sum(diag(ct))/sum(ct)
 }
 results.vec
 #Results.vec gives the LOOCV results - optimally 7 variables gives 76.8% accuracy, using the following:
 # Mode6 
 # Mode7 
 # Mode2 
 # Mode10
 # Mode12
 # Mode1 
 # Mode14
 # 

#sda.fit = sda(as.matrix(dat.rank[,-class.column]), as.matrix(dat.rank[,class.column],verbose=F))
sda.list=list()
 for (i in 1:69){
   sda.fit = sda(as.matrix(dat.rank[-i,-class.column]), as.matrix(dat.rank[-i,class.column]),verbose=F)
   sda.list[[i]] = predict(sda.fit, as.matrix(dat.rank[i,-class.column]),verbose=F) # using all features
 }
predicted.sda<-1:69
for (i in 1:69)  predicted.sda[i]<-as.numeric(sda.list[[i]]$class)

predicted.sda<-predicted.sda-1

ct <- table(dat2$OA, predicted.sda)
sum(diag(ct))/sum(ct)














####### Marco's code

Data <- read.table("multivariableRegressionDataAgeRestrictedBMIRestricted.csv",header=T,sep=',')
attach(Data)
names(Data)
data2 <- Data[-c(21,46),]
library(caret)
library(MASS)
lda1 <- lda(OA~Mode2+Mode6+Mode7+Age+Male+BMI)
summary(lda1)
lda1Class <- predict(lda1)
confusionMatrix(factor(lda1Class$class),factor(OA),positive = "1")
lda1_LOOCV <- train(Group~Mode1+Mode6+Mode7+Mode10+Age+Male+BMI, data=Data, method = "lda", trControl = trainControl(method="LOOCV",classProbs=TRUE,summaryFunction=twoClassSummary),metric="ROC")
lda1_LOOCV



########################
### Shrinking the Covariance matrix and doing the PCA first
dat<-read.csv("Marco Data_FULL.csv")
dat2 <- dat[-c(21,46),]
lda.dat<-dat2[,-c(1:4)] #remove the 1st 4 columns which are the response [,4] or not numeric [ID, Group, Sex, OA [response], Male [binary]
z_dat2 <- lda.dat %>% psycho::standardize() 
p = dim(z_dat2)[2]

s1 = cov(z_dat2)

require(corpcor) #for cov.shrink
s2 = cov.shrink(z_dat2, verbose=F)
E1=eigen(s1)
E2=eigen(s2)
lambda1=E1$values
P1=E1$vectors 
lambda2=E2$values
P2=E2$vectors 


100*lambda1[1:20]/(sum(diag(s1)))
100*lambda2[1:20]/(sum(diag(s2)))

#Plot the eigen values
plot(1:20, 100*lambda1[1:20]/p, type="b", xlab="PC axis number",
           ylab="Percent variation explained", ylim=c(0,60), las=1,
           main="Scree plot for Full Marco Data")

#Add shrinkage estimate
points(1:20, 100*lambda2[1:20]/p, type="b",col="red")

#Scores of the 67 datapoints - these can be used as input to the LDA
U1=scale(z_dat2)%*%P1
U2=scale(z_dat2)%*%P2
#Look at first 20 rows of 1st 5 axes
U1[1:20,1:5];U2[1:20,1:5]

dat.U1=data.frame(OA=dat2$OA,U1[,1:66])
dat.U2=data.frame(OA=dat2$OA,U2[,1:66])
require(MASS)
mod.lda1<-lda(as.factor(OA) ~ .,data=dat.U1,CV = TRUE)
mod.lda2<-lda(as.factor(OA) ~ .,data=dat.U2,CV = TRUE)

ct1 <- table(dat2$OA, mod.lda1$class)
ct2 <- table(dat2$OA, mod.lda2$class)
sum(diag(ct1))/sum(ct1)
sum(diag(ct2))/sum(ct2)

#Calculate the LDA unsing algebra

#Need to calculate 2 things
#1. Pooled covariance matrix [weighted average group covariance matrices]
#2. Between group means covariances

 g=nlevels(factor(Iris$Sp))
 W/(N-g)
 
 species.levels=levels(Iris$Species)
 s1=s2=s3=cov(Iris[,1:4])
g=list()
 for (i in 1:3){
    spec.dat=Iris[which(Iris$Species==species.levels[i]),1:4]
  g[[i]]= cov(spec.dat)
 }

#See Practical 9
#Generally, the formula is sum(  (n_i -1) x S_i  ) / (N - g)
#Where n_I & S_i are the sample size and  covariance matrix of the ith group
#In the Iris data case: 
#V=49*(g[[1]]+g[[2]]+g[[3]])/(150-3)


