-- Customer Churn database (MySQL 8.x). Run via `python -m database.initialize_db`
-- or manually in MySQL Workbench.

CREATE DATABASE IF NOT EXISTS customer_churn_db
    CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE customer_churn_db;

CREATE TABLE IF NOT EXISTS customers (
    customer_id      VARCHAR(20)    NOT NULL,
    gender           VARCHAR(10)    NOT NULL,
    senior_citizen   TINYINT(1)     NOT NULL,
    partner          TINYINT(1)     NOT NULL,
    dependents       TINYINT(1)     NOT NULL,
    tenure           INT            NOT NULL,
    contract         VARCHAR(20)    NOT NULL,
    internet_service VARCHAR(20)    NOT NULL,
    monthly_charges  DECIMAL(8,2)   NOT NULL,
    total_charges    DECIMAL(10,2)  NOT NULL,
    churn            TINYINT(1)     NOT NULL,
    PRIMARY KEY (customer_id),
    INDEX idx_customers_contract (contract),
    INDEX idx_customers_churn (churn),
    INDEX idx_customers_internet (internet_service),
    CONSTRAINT chk_customers_tenure CHECK (tenure >= 0)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS predictions (
    prediction_id        INT            NOT NULL AUTO_INCREMENT,
    customer_id          VARCHAR(20)    NULL,
    churn_probability    DECIMAL(6,5)   NOT NULL,
    predicted_churn      TINYINT(1)     NOT NULL,
    risk_category        VARCHAR(10)    NOT NULL,
    model_name           VARCHAR(50)    NOT NULL,
    prediction_timestamp DATETIME       NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (prediction_id),
    INDEX idx_predictions_customer (customer_id),
    INDEX idx_predictions_timestamp (prediction_timestamp),
    INDEX idx_predictions_risk (risk_category),
    CONSTRAINT fk_predictions_customer FOREIGN KEY (customer_id)
        REFERENCES customers (customer_id) ON DELETE SET NULL ON UPDATE CASCADE,
    CONSTRAINT chk_predictions_probability CHECK (churn_probability BETWEEN 0 AND 1)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS model_metrics (
    metric_id     INT          NOT NULL AUTO_INCREMENT,
    model_name    VARCHAR(50)  NOT NULL,
    accuracy      DOUBLE       NOT NULL,
    `precision`   DOUBLE       NOT NULL,
    recall        DOUBLE       NOT NULL,
    f1_score      DOUBLE       NOT NULL,
    roc_auc       DOUBLE       NOT NULL,
    pr_auc        DOUBLE       NOT NULL,
    training_time DOUBLE       NOT NULL COMMENT 'seconds: hyper-parameter tuning + final fit',
    PRIMARY KEY (metric_id),
    INDEX idx_metrics_model (model_name)
) ENGINE=InnoDB;
