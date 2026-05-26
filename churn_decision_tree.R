# Bank Customer Churn Prediction - Decision Tree Analysis
# Dataset: Kaggle - Bank Customer Churn Dataset

# Install packages (run once)
# install.packages("rpart")
# install.packages("rpart.plot")
# install.packages("caret")
# install.packages("rattle")

# Load libraries
library(rpart)
library(rpart.plot)
library(caret)
library(rattle)

# Load dataset
data_file <- read.table("Bank_Customer_Churn_Prediction.csv", 
                        sep = ",", header = TRUE)

# Explore data
head(data_file)
sum(is.na(data_file))  # Check for missing values => 0

# Convert categorical variables to factors
data_file$churn          <- as.factor(data_file$churn)
data_file$country        <- as.factor(data_file$country)
data_file$gender         <- as.factor(data_file$gender)
data_file$credit_card    <- as.factor(data_file$credit_card)
data_file$active_member  <- as.factor(data_file$active_member)
data_file$products_number <- as.factor(data_file$products_number)

# Simple Decision Tree
treeAnalysis <- rpart(churn ~ credit_score + country + gender + age + 
                      tenure + balance + products_number + credit_card + 
                      active_member + estimated_salary, 
                      data = data_file)
rpart.plot(treeAnalysis)

# Train/Test Split (70/30)
set.seed(123)
index <- createDataPartition(y = data_file$churn, p = 0.7, list = FALSE)
train.set <- data_file[index, ]
test.set  <- data_file[-index, ]

# Cross-validated Decision Tree using caret
churn.tree <- train(
  churn ~ credit_score + country + gender + age + tenure + balance +
    products_number + credit_card + active_member + estimated_salary,
  data = train.set,
  method = "rpart",
  trControl = trainControl(method = "cv")
)

# Model summary
summary(churn.tree$finalModel)

# Visualize tree
plot(churn.tree$finalModel, uniform = TRUE, main = "Classification Tree")
text(churn.tree$finalModel, use.n = TRUE, all = TRUE, cex = .8)
fancyRpartPlot(churn.tree$finalModel)

# Predict on test set
churn.tree.predict <- predict(churn.tree, newdata = test.set)

# Evaluate accuracy
error.rate <- round(mean(churn.tree.predict != test.set$churn), 2)
cat("Error Rate:", error.rate, "\n")
cat("Accuracy:", 1 - error.rate, "\n")
