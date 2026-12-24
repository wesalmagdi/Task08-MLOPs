# ML Proposal

Status: approved

## Request
Design a real-time credit card fraud detection system using a highly imbalanced transaction dataset. The system must prevent data leakage, handle class imbalance, support low-latency inference, and include continuous monitoring and automated retraining.

## Data plan
### Data Requirements & Preprocessing
*   **Requirements**: High-volume transaction logs (timestamp, amount, merchant category, location) paired with binary labels (fraud/legit). Minimum 10k samples per class for statistical stability.
*   **Preprocessing**:
    *   **Imputation**: Replace missing amounts with median; drop rows with >5% missing features.
    *   **Encoding**: One-hot encode categorical variables (merchant, currency); ordinal encoding for transaction IDs.
    *   **Normalization**: Standardize numerical features to zero mean/unit variance to aid gradient descent in deep learning models.

### Feature Engineering
*   **Temporal Features**: Extract time-of-day, day-of-week, and rolling window statistics (mean/std of last 60 transactions) to capture behavioral drift.
*   **Geospatial Features**: Calculate distance from home address (if available) and velocity metrics (distance/time between consecutive transactions).
*   **Interaction Terms**: Create features like `amount / frequency` or `log(amount)` to normalize skewed distributions.

### Imbalance Handling
*   **Resampling**: Apply SMOTE (Synthetic Minority Over-sampling Technique) only on the training set; use undersampling (random or Tomek links) on validation/test sets to preserve true distribution.
*   **Class Weights**: Set class weights inversely proportional to frequency in loss functions (`weight_fraud = N_total / (2 * N_fraud)`).
*   **Threshold Tuning**: Optimize decision threshold based on F1-score rather than accuracy, targeting a recall >0.85 for fraud cases.

### Splitting & Leakage Prevention
*   **Temporal Split**: Use strictly chronological train/validation/test splits (e.g., Jan–Jun / Jul–Sep / Oct–Dec) to simulate real-time inference and prevent look-ahead bias.
*   **Leakage Guards**:
    *   Exclude any features derived from future timestamps or post-transaction metadata.
    *   Ensure data pipelines do not cache recent fraud patterns into training inputs.
    *   Validate splits by checking label distribution consistency across time windows.

### Inference & Monitoring
*   **Latency Optimization**: Deploy quantized models (INT8) via ONNX Runtime for sub-50ms inference latency.
*   **Continuous Monitoring**: Track drift metrics (KS-test, PSI) on incoming data streams; trigger alerts if fraud rate deviates >20% from baseline.
*   **Automated Retraining**: Schedule nightly retraining using the last 3 months of data; deploy new models via A/B testing with automatic rollback if validation F1-score drops below threshold.

## Model plan
### Model Selection & Architecture
*   **Model**: Two-stream Deep Neural Network (DNN) with a dedicated temporal stream for rolling window features and a spatial stream for geospatial metrics.
*   **Justification**: Handles high dimensionality and complex non-linear interactions better than traditional ML; the two-stream design isolates temporal drift from static behavioral patterns, improving generalization on unseen time windows.
*   **Architecture**: Input layer $\to$ Batch Normalization $\to$ 3 Dense layers (128/64/32 units) with LeakyReLU activation $\to$ Dropout (0.3) $\to$ Sigmoid output.

### Loss Function & Training Strategy
*   **Loss**: Focal Loss ($\alpha=0.25, \gamma=2.0$) to address class imbalance more robustly than standard weighted cross-entropy by down-weighting easy examples.
*   **Training**: Adam optimizer ($\beta_1=0.9, \beta_2=0.999, \epsilon=1e-8$, lr=$1e-3$) with cosine annealing schedule.
*   **Regularization**: L2 regularization ($\lambda=1e-4$) to prevent overfitting on synthetic SMOTE samples.

### Inference & Deployment
*   **Optimization**: ONNX Runtime with INT8 quantization for sub-50ms latency; fused layer normalization and GEMM kernels.
*   **Monitoring**: Online KS-test on feature distributions every 1 hour; PSI alerting if $>0.1$.
*   **Retraining**: Automated nightly pipeline using last 3 months of data; A/B testing with automatic rollback if validation F1 drops $<\Delta=0.02$.

### Baselines & Metrics
*   **Baselines**: Logistic Regression (baseline), Random Forest (ensemble), and Isolation Forest (anomaly detection) for comparison.
*   **Metrics**: Primary: F1-score (target $>0.85$); Secondary: Precision, Recall, ROC-AUC; Latency: P99 inference time $<50$ms.
*   **Assumptions**: Transaction logs are fully labeled; no external knowledge of fraud patterns exists at inference time; hardware supports INT8 acceleration.

## Deployment plan
# MLOps Implementation Plan: Fraud Detection System

### Experiment Tracking & Versioning
*   **Tool**: MLflow integrated with Git LFS for artifact storage.
*   **Strategy**: Tag experiments by `date`, `model_version`, and `data_split`. Log hyperparameters, metrics (F1, AUC), and model artifacts (ONNX).
*   **Baseline Management**: Store baseline F1 scores in a registry; new runs must exceed baseline by $\Delta > 0.02$ to qualify for promotion.

### CI/CD Pipeline
*   **Trigger**: Automated on push to `main` branch or nightly cron job for retraining.
*   **Stages**:
    1.  **Lint & Unit Tests**: Validate code quality and data schema integrity.
    2.  **Training**: Execute training script with Focal Loss; enforce temporal split validation.
    3.  **Evaluation**: Run offline metrics (F1, Precision, Recall) against held-out test set; check for overfitting on SMOTE samples.
    4.  **Quantization**: Convert PyTorch model to ONNX and apply INT8 quantization via `onnxruntime.quantization`.
    5.  **Deployment**: Push containerized image to registry; deploy to staging environment.

### Serving & Latency Optimization
*   **Inference Engine**: ONNX Runtime with fused kernels and GEMM acceleration.
*   **Latency Targets**: P99 latency $< 50$ms; batch size tuned for throughput vs. latency trade-off.
*   **Traffic Split**: A/B testing framework (e.g., Kserve or custom gateway) routing 10% traffic to new model version.

### Monitoring, Drift & Retraining
*   **Drift Detection**: Online KS-test and PSI calculated hourly on incoming feature distributions; alert if drift $> 20\%$ from baseline.
*   **Performance Monitoring**: Track inference latency distribution and prediction confidence calibration.
*   **Automated Retraining**: Nightly pipeline ingests last 3 months of data; applies SMOTE only to training folds.
*   **Rollback Logic**: Automatic rollback if new model validation F1-score drops $< 0.02$ relative to current production baseline.

### Assumptions
*   Transaction logs are fully labeled with no external fraud pattern leakage.
*   Hardware infrastructure supports INT8 acceleration and high-throughput streaming.
*   Historical data is available for temporal splits without look-ahead bias.

## Review
The proposal is well-structured and addresses the key requirements for a real-time credit card fraud detection system. The plans for data preprocessing, feature engineering, imbalance handling, splitting, and leakage prevention are comprehensive and align with industry best practices. The model selection and architecture are also well-justified, and the use of a two-stream DNN with a temporal stream and a spatial stream is a good approach to handle high dimensionality and complex non-linear interactions. The deployment plan is also thorough, with a clear description of the MLOps implementation, experiment tracking, and versioning. The use of MLflow and Git LFS for artifact storage is a good choice. The CI/CD pipeline is well-defined, with clear stages and triggers. The serving and latency optimization plan is also good, with the use of ONNX Runtime and fused kernels. The monitoring, drift, and retraining plan is also thorough, with clear descriptions of drift detection, performance monitoring, and automated retraining. Overall, the proposal is well-written and addresses all the key requirements for a real-time credit card fraud detection system.
