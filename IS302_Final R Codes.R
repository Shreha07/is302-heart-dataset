# Group Members:
# Shreshtha Sharma (S11220274)
# ByungMin Hyun (S11187414)
# Dohyun Park (S11183653)
# Rishav Shah (S11214372)
# Kishen Prasad (S11224206)

# --- 0. Clear workspace and load libraries ---
rm(list = ls())

# --- Install and load required libraries ---
packages <- c("tidyverse", "caret", "RWeka", "rpart", "randomForest",
              "rpart.plot", "pROC", "cluster", "factoextra", "gridExtra", "corrplot")
installed <- rownames(installed.packages())
for (p in packages) if (!p %in% installed) install.packages(p, dependencies = TRUE)

library(tidyverse)
library(caret)
library(RWeka)
library(rpart)
library(randomForest)
library(rpart.plot)
library(pROC)
library(cluster)
library(factoextra)
library(gridExtra)
library(corrplot)

# --- Set working directory (replace with your own path) ---
setwd("C:/Users/krish/OneDrive/Desktop/2025_IS302_S11220274_S11187414_S11183653_S11214372_S11224206/IS302_Final Project/Project")

# --- 1. Import data ---
cardio <- read.csv("cardio_train.csv", sep = ";", stringsAsFactors = FALSE)
cardio <- cardio %>% mutate(age = age / 365)

# --- 2. Clean height and weight ---
cardio <- cardio %>%
  mutate(
    height = as.numeric(height),
    weight = as.numeric(weight),
    height = case_when(
      height < 130 ~ median(height[height >= 130 & height <= 200], na.rm = TRUE),
      height > 200 ~ median(height[height >= 130 & height <= 200], na.rm = TRUE),
      TRUE ~ height
    ),
    weight = case_when(
      weight < 40 ~ median(weight[weight >= 40 & weight <= 170], na.rm = TRUE),
      weight > 170 ~ median(weight[weight >= 40 & weight <= 170], na.rm = TRUE),
      TRUE ~ weight
    )
  )

# --- 3. Clean blood pressure ---
cardio <- cardio %>%
  mutate(
    ap_hi = as.numeric(ap_hi),
    ap_lo = as.numeric(ap_lo),
    ap_hi = case_when(
      ap_hi > 10000 ~ ap_hi / 100,
      ap_hi > 500   ~ ap_hi / 10,
      ap_hi < 0     ~ abs(ap_hi),
      ap_hi < 70    ~ median(ap_hi[ap_hi >= 70 & ap_hi <= 250], na.rm = TRUE),
      ap_hi > 250   ~ median(ap_hi[ap_hi >= 70 & ap_hi <= 250], na.rm = TRUE),
      TRUE ~ ap_hi
    ),
    ap_lo = case_when(
      ap_lo > 5000 ~ ap_lo / 100,
      ap_lo > 500  ~ ap_lo / 10,
      ap_lo < 0    ~ abs(ap_lo),
      ap_lo < 40   ~ median(ap_lo[ap_lo >= 40 & ap_lo <= 150], na.rm = TRUE),
      ap_lo > 150  ~ median(ap_lo[ap_lo >= 40 & ap_lo <= 150], na.rm = TRUE),
      TRUE ~ ap_lo
    )
  )

# --- 4. Compute BMI and BP category ---
cardio <- cardio %>%
  mutate(bmi = weight / ((height / 100) ^ 2)) %>%
  mutate(bp = case_when(
    ap_hi < 100 & ap_lo < 65                     ~ "Low",
    ap_hi >= 100 & ap_hi < 140 & ap_lo >= 65 & ap_lo < 90 ~ "Normal",
    ap_hi >= 140 | ap_lo >= 90                   ~ "High",
    TRUE                                         ~ "Other"
  ))

# --- 5. Convert categorical and ordinal variables ---
cardio <- cardio %>%
  mutate(
    gender = factor(gender),
    smoke  = factor(smoke),
    alco   = factor(alco),
    active = factor(active),
    bp     = factor(bp, levels = c("Low", "Normal", "High", "Other"))
  )

cardio$cholesterol <- factor(as.character(cardio$cholesterol),
                             levels = c("1","2","3"), ordered = TRUE)
cardio$gluc <- factor(as.character(cardio$gluc),
                      levels = c("1","2","3"), ordered = TRUE)
cardio$cardio <- factor(ifelse(cardio$cardio == 1, "yes", "no"),
                        levels = c("no","yes"))

# --- 6. Exploratory Data Analysis ---
cardio <- cardio %>%
  mutate(age_group = cut(age, breaks = c(20,30,40,50,60,70), right = FALSE))

ggplot(cardio, aes(x = age_group, fill = cardio)) +
  geom_bar(position = "fill") +
  scale_fill_manual(values = c("skyblue","steelblue"),
                    labels = c("No CVD","CVD")) +
  labs(title = "CVD Proportion by Age Group", x = "Age Group", y = "Proportion") +
  theme_minimal()

ggplot(cardio, aes(x = bp, fill = cardio)) +
  geom_bar(position = "fill") +
  scale_fill_manual(values = c("skyblue","steelblue"),
                    labels = c("No CVD","CVD")) +
  labs(title = "CVD Proportion by Blood Pressure", x = "Blood Pressure Category", y = "Proportion") +
  theme_minimal()

cardio <- cardio %>% mutate(pp = ap_hi - ap_lo)
num_vars <- cardio %>% select(age, bmi, ap_hi, ap_lo, pp)
corrplot(cor(num_vars), method = "color")

# --- 7. Statistical Tests ---
t.test(age ~ cardio, data = cardio)
t.test(bmi ~ cardio, data = cardio)
t.test(pp ~ cardio, data = cardio)

chi_vars <- c("gender","bp","cholesterol","gluc","smoke","alco","active")
for (v in chi_vars) {
  print(v)
  print(chisq.test(table(cardio[[v]], cardio$cardio)))
}

# --- 8. Split data ---
set.seed(123)
train_index <- createDataPartition(cardio$cardio, p = 0.7, list = FALSE)
train <- cardio[train_index, ]
test  <- cardio[-train_index, ]

ctrl <- trainControl(method = "repeatedcv", number = 5, repeats = 3,
                     classProbs = TRUE, summaryFunction = twoClassSummary)

formula <- cardio ~ age + gender + bmi + ap_hi + ap_lo + cholesterol + gluc + smoke + alco + active

# --- 9. Logistic Regression ---
log_model <- train(formula, data = train, method = "glm", family = "binomial",
                   metric = "ROC", trControl = ctrl)
log_pred_prob <- predict(log_model, newdata = test, type = "prob")[,"yes"]
log_pred_class <- ifelse(log_pred_prob > 0.5, "yes", "no") %>% factor(levels = c("no","yes"))
conf_log <- confusionMatrix(log_pred_class, test$cardio, positive = "yes")
print(conf_log)
log_roc <- roc(response = test$cardio, predictor = log_pred_prob)
cat("AUC (Logistic Regression):", auc(log_roc), "\n\n")

# --- 10. Decision Tree---
rpart_grid <- expand.grid(cp = seq(0.001, 0.05, length = 10))
tree_model <- train(
  formula,
  data = train,
  method = "rpart",
  metric = "ROC",
  trControl = ctrl,
  tuneGrid = rpart_grid
)

rpart.plot(
  tree_model$finalModel,
  type = 4,
  extra = 104,
  fallen.leaves = TRUE,
  box.palette = c("skyblue", "steelblue"),
  main = "Decision Tree for CVD Prediction"
)

tree_pred_prob  <- predict(tree_model, newdata = test, type = "prob")[,"yes"]
tree_pred_class <- predict(tree_model, newdata = test)
conf_tree <- confusionMatrix(tree_pred_class, test$cardio, positive = "yes")
print(conf_tree)
tree_roc <- roc(response = test$cardio, predictor = tree_pred_prob)
cat("AUC (Decision Tree):", auc(tree_roc), "\n\n")

# --- 11. PART Model ---
part_model <- PART(formula, data = train)
part_pred_class <- predict(part_model, newdata = test)
conf_part <- confusionMatrix(part_pred_class, test$cardio, positive = "yes")
print(conf_part)
part_pred_prob <- predict(part_model, newdata = test, type = "prob")[,"yes"]
part_roc <- roc(response = test$cardio, predictor = part_pred_prob)
cat("AUC (PART Model):", auc(part_roc), "\n\n")

# --- 12. Random Forest ---
rf_model <- randomForest(formula, data = train, ntree = 200, mtry = 4, importance = TRUE)
rf_pred_class <- predict(rf_model, newdata = test)
conf_rf <- confusionMatrix(rf_pred_class, test$cardio, positive = "yes")
print(conf_rf)
rf_pred_prob <- predict(rf_model, newdata = test, type = "prob")[,"yes"]
rf_roc <- roc(response = test$cardio, predictor = rf_pred_prob)
cat("AUC (Random Forest):", auc(rf_roc), "\n\n")
varImpPlot(rf_model, main = "Variable Importance in Random Forest Model",
           col = "steelblue", pch = 19, cex = 1.0)

# --- 13. ROC Comparison ---
roc_list <- list(
  Logistic     = log_roc,
  DecisionTree = tree_roc,
  RandomForest = rf_roc,
  PART         = part_roc
)
plot(roc_list$Logistic, col = "skyblue", lwd = 2, main = "ROC Curve Comparison")
plot(roc_list$DecisionTree, col = "steelblue", add = TRUE)
plot(roc_list$RandomForest, col = "darkblue", add = TRUE)
plot(roc_list$PART, col = "navy", add = TRUE)
legend("bottomright", legend = names(roc_list),
       col = c("skyblue","steelblue","darkblue","navy"), lwd = 2)
sapply(roc_list, auc)

# --- 14. K-Means Clustering ---
unsup_vars <- c("age","bmi","ap_hi","ap_lo","cholesterol","gluc")
unsupervised_data <- cardio %>%
  select(all_of(unsup_vars)) %>%
  mutate_if(is.ordered, as.numeric) %>%
  mutate_if(is.factor, as.numeric) %>%
  na.omit()
unsupervised_scaled <- scale(unsupervised_data)

# Elbow Method
wss <- sapply(1:10, function(k) kmeans(unsupervised_scaled, centers = k, nstart = 25)$tot.withinss)
plot(1:10, wss, type = "b", pch = 19, col = "steelblue",
     main = "Elbow Method for Optimal k", xlab = "Number of Clusters (k)", ylab = "Within SS")

# KMeans
k_opt <- 3
kmeans_model <- kmeans(unsupervised_scaled, centers = k_opt, nstart = 25)

# PCA Visualization
pca <- prcomp(unsupervised_scaled)
pca_df <- data.frame(pca$x[,1:2], cluster = factor(kmeans_model$cluster))
ggplot(pca_df, aes(PC1, PC2, color = cluster)) +
  geom_point(alpha = 0.6) +
  scale_color_manual(values = c("skyblue","steelblue","navy")) +
  labs(title = paste("K-Means Clustering (k =", k_opt, ")")) +
  theme_minimal()

# Cluster Summary
cluster_summary <- unsupervised_data %>%
  mutate(cluster = kmeans_model$cluster) %>%
  group_by(cluster) %>%
  summarise_all(mean)
print(cluster_summary)
