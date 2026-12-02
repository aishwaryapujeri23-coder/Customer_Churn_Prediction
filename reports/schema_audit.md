# MySQL Schema Audit

**Audit date:** 2026-11-30  
**Target:** MySQL Community Server 8.0.45, `customer_churn_db`  
**Scope:** Read-only comparison of `database/schema.sql`, SQLAlchemy models and database code, and live MySQL metadata. No schema, table, or record was modified.

## Summary

| Area | Result |
|---|---|
| MySQL 8.0.45 SQL syntax / non-MSSQL syntax | PASS |
| Required tables and column structure | PASS |
| Primary keys, indexes, and FK target/actions | PASS |
| Nullability and decimal definitions | PASS |
| Live SQL file definitions vs live table definitions | PASS for columns and constraints |
| ORM equivalence | **FAIL: metric `Float` compiles as MySQL `FLOAT`, while SQL/live are `DOUBLE`** |
| Collation reproducibility | **FAIL: file’s new-database collation is `utf8mb4_unicode_ci`; live database/tables are `utf8mb4_0900_ai_ci`** |
| Timestamp timezone semantics | **FAIL: server-side default uses system time (UTC+05:30); ORM Python default creates UTC-naive values** |
| Duplicate definitions / unexpected tables or indexes | PASS |
| Production data impact | PASS: read-only audit; counts remained customers 0, predictions 1, model_metrics 4 |

The SQL file is valid for MySQL 8.0.45 and its table structures match the live structures. The failures are cross-layer/environment consistency issues, not evidence that the live tables need to be dropped or recreated. No corrected `schema.sql` was issued: changing the metric column type or choosing a collation/timezone policy in DDL alone would not correct the ORM mismatch and could cause unintended compatibility changes.

## Evidence and check results

### Server, connection, and SQL dialect

| Check | Result | Evidence |
|---|---|---|
| Connected server is MySQL 8.0.45 | PASS | `SELECT VERSION()` returned `8.0.45`. |
| Connected database is the intended production database | PASS | `SELECT DATABASE()` returned `customer_churn_db`. |
| SQLAlchemy driver is MySQL, not MSSQL | PASS | `database/connection.py` builds `mysql+mysqlconnector`; live connection succeeded. |
| DDL uses MySQL syntax, not MSSQL syntax | PASS | Uses `CREATE DATABASE IF NOT EXISTS`, `USE`, InnoDB, backtick quoting, `AUTO_INCREMENT`, `TINYINT(1)`, `ENGINE=InnoDB`, and MySQL `CHECK`. No `GO`, `IDENTITY`, bracket identifiers, or MSSQL batch syntax were found. |
| MySQL 8 checks are supported | PASS | Live server reports the two expected named `CHECK` constraints. MySQL 8.0.45 enforces `CHECK` constraints. |
| SQL script splitting/initialization path | PASS with limitation | `initialize_db.split_statements` can split the current file; initialization filters the `CREATE DATABASE` and `USE` statements and creates the database using `config.DB_NAME`. `CREATE TABLE IF NOT EXISTS` does not migrate an existing table to match a changed DDL. |

`TINYINT(1)` is valid in MySQL 8.0.45 and corresponds to SQLAlchemy/MySQL boolean representation; MySQL’s integer display-width syntax is deprecated for future compatibility, but this syntax remains accepted in the audited server version.

### Table and column definitions

All three tables are present and use InnoDB. Live column order, type, length/precision, nullability, and defaults were queried through `information_schema.COLUMNS` and confirmed against `SHOW CREATE TABLE`.

#### `customers`

| Column | SQL file / live definition | Nullable | Result |
|---|---|---:|---|
| `customer_id` | `VARCHAR(20)` | NO | PASS; primary key |
| `gender` | `VARCHAR(10)` | NO | PASS |
| `senior_citizen` | `TINYINT(1)` | NO | PASS; SQLAlchemy `Boolean` maps to MySQL boolean/tinyint semantics |
| `partner` | `TINYINT(1)` | NO | PASS; SQLAlchemy `Boolean` mapping |
| `dependents` | `TINYINT(1)` | NO | PASS; SQLAlchemy `Boolean` mapping |
| `tenure` | `INT` | NO | PASS |
| `contract` | `VARCHAR(20)` | NO | PASS |
| `internet_service` | `VARCHAR(20)` | NO | PASS |
| `monthly_charges` | `DECIMAL(8,2)` | NO | PASS; SQLAlchemy `Numeric(8,2)` |
| `total_charges` | `DECIMAL(10,2)` | NO | PASS; SQLAlchemy `Numeric(10,2)` |
| `churn` | `TINYINT(1)` | NO | PASS; SQLAlchemy `Boolean` mapping |

#### `predictions`

| Column | SQL file / live definition | Nullable | Default | Result |
|---|---|---:|---|---|
| `prediction_id` | `INT AUTO_INCREMENT` | NO | generated ID | PASS; primary key |
| `customer_id` | `VARCHAR(20)` | YES | none | PASS; matches nullable ORM FK |
| `churn_probability` | `DECIMAL(6,5)` | NO | none | PASS; SQLAlchemy `Numeric(6,5)` |
| `predicted_churn` | `TINYINT(1)` | NO | none | PASS; SQLAlchemy `Boolean` mapping |
| `risk_category` | `VARCHAR(10)` | NO | none | PASS |
| `model_name` | `VARCHAR(50)` | NO | none | PASS |
| `prediction_timestamp` | `DATETIME` | NO | `CURRENT_TIMESTAMP` | PASS for SQL/live type and server default; see timezone finding below |

#### `model_metrics`

| Column | SQL file / live definition | Nullable | Result |
|---|---|---:|---|
| `metric_id` | `INT AUTO_INCREMENT` | NO | PASS; primary key |
| `model_name` | `VARCHAR(50)` | NO | PASS |
| `accuracy` | `DOUBLE` | NO | PASS in SQL/live; **ORM mismatch** |
| `precision` | `DOUBLE` (backtick-quoted identifier) | NO | PASS in SQL/live; **ORM mismatch** |
| `recall` | `DOUBLE` | NO | PASS in SQL/live; **ORM mismatch** |
| `f1_score` | `DOUBLE` | NO | PASS in SQL/live; **ORM mismatch** |
| `roc_auc` | `DOUBLE` | NO | PASS in SQL/live; **ORM mismatch** |
| `pr_auc` | `DOUBLE` | NO | PASS in SQL/live; **ORM mismatch** |
| `training_time` | `DOUBLE`, comment `seconds: hyper-parameter tuning + final fit` | NO | PASS in SQL/live; **ORM mismatch** |

### Keys, indexes, and constraints

| Check | Result | Evidence |
|---|---|---|
| `customers` primary key | PASS | `PRIMARY KEY (customer_id)` exists in SQL, ORM metadata, and live table. |
| `predictions` primary key | PASS | `PRIMARY KEY (prediction_id)`; auto-increment behavior is live. |
| `model_metrics` primary key | PASS | `PRIMARY KEY (metric_id)`; auto-increment behavior is live. |
| Customer indexes | PASS | `idx_customers_contract(contract)`, `idx_customers_churn(churn)`, and `idx_customers_internet(internet_service)` each occur once in SQL, ORM metadata, and live metadata. |
| Prediction indexes | PASS | `idx_predictions_customer(customer_id)`, `idx_predictions_timestamp(prediction_timestamp)`, and `idx_predictions_risk(risk_category)` each occur once in SQL, ORM metadata, and live metadata. |
| Metric index | PASS | `idx_metrics_model(model_name)` occurs once in SQL, ORM metadata, and live metadata. |
| No unexpected duplicate indexes | PASS | Live index names and columns match the expected indexes; the FK’s supporting customer index is the declared `idx_predictions_customer`. |
| Customer tenure check | PASS | `chk_customers_tenure CHECK (tenure >= 0)` is present in all three definitions. |
| Prediction probability check | PASS | `chk_predictions_probability CHECK (churn_probability BETWEEN 0 AND 1)` is present in all three definitions. |
| Prediction/customer FK | PASS | `predictions.customer_id` references `customers.customer_id`; live rules are `ON DELETE SET NULL`, `ON UPDATE CASCADE`. This matches SQL and ORM. |
| Foreign-key/nullability compatibility | PASS | The referencing column is nullable, so `ON DELETE SET NULL` is valid. The referenced primary key is `VARCHAR(20)`, matching the FK column. |

### Cross-layer discrepancies and recommendations

#### 1. Metric floating-point type: FAIL

`database/schema.sql` and the live `model_metrics` table use MySQL `DOUBLE`. `database/models.py` declares SQLAlchemy `Float` for these seven fields. Compiling the ORM metadata with SQLAlchemy’s MySQL dialect renders those columns as `FLOAT`, not `DOUBLE`. Thus `Base.metadata.create_all()` on MySQL can produce a lower-precision schema than `schema.sql` and the current live database. Existing queries and inserts work, but schema-generation paths are not equivalent.

**Recommendation:** Align the ORM with the intended live/source type, for example use the MySQL `DOUBLE` type or an explicitly verified 53-bit float mapping for those fields. Do not change the SQL/live columns to `FLOAT` without a deliberate precision decision.

#### 2. Database/table collation: FAIL (environment-dependent)

The source file creates a missing database with `utf8mb4_unicode_ci`, while the live database default and all three live table collations are `utf8mb4_0900_ai_ci`. The current `CREATE DATABASE IF NOT EXISTS` does not change an already-existing database’s collation, and the table DDL does not explicitly set table charset/collation; new tables inherit the database default.

**Recommendation:** Decide which collation is the intended standard, then make the database/table creation policy explicit and consistent. Do not run `ALTER DATABASE` or convert tables as part of this audit; collation changes can affect comparisons, uniqueness, and indexes.

#### 3. Timestamp timezone behavior: FAIL (runtime consistency)

The SQL/live server default is `DATETIME DEFAULT CURRENT_TIMESTAMP`. The ORM additionally sets Python default `_utcnow()`, which produces a naive UTC datetime. The live MySQL session/global timezone is `SYSTEM`, and `NOW() - UTC_TIMESTAMP()` returned `05:30:00`. ORM inserts that use the Python default are therefore UTC-naive; SQL inserts relying on the server default use system-local wall time. Both fit the `DATETIME` type, but they do not represent the same instant under the observed server configuration.

**Recommendation:** Select and document one policy (preferably UTC), then align application and database defaults. Do not change the live default during this audit. If using a server-side UTC expression, validate it on the target MySQL 8 version and check downstream display/reporting assumptions first.

#### 4. Collation documentation and CREATE DATABASE behavior

`initialize_db.create_schema()` creates databases with `utf8mb4_unicode_ci` when they do not exist. The SQL file also contains `CREATE DATABASE` and `USE customer_churn_db`; the Python initializer filters those statements and uses `config.DB_NAME` instead. This is safe for its current configured target but means manual SQL execution and Python initialization should be kept consistent if the database name or collation policy changes.

`database.connection.build_url(include_database=False)` returns `DATABASE_URL` unchanged when that override is configured. In that configuration, the initializer's server-level connection may still target the database named in the URL rather than a server-only URL. The current live connection is correct; this is a static configuration caveat for deployments that set `DATABASE_URL`.

#### 5. Initialization is not a migration tool

`CREATE TABLE IF NOT EXISTS` creates absent tables but does not reconcile existing columns, indexes, defaults, or collations. The preflight tablespace check in `initialize_db.py` is useful for surfacing MySQL 1812 without destructive repair, but normal initialization should not be treated as a schema migration.

## Live database snapshot

| Table | Engine | Rows at audit | Live collation |
|---|---|---:|---|
| `customers` | InnoDB | 0 | `utf8mb4_0900_ai_ci` |
| `predictions` | InnoDB | 1 | `utf8mb4_0900_ai_ci` |
| `model_metrics` | InnoDB | 4 | `utf8mb4_0900_ai_ci` |

The audit used read-only `SELECT`, `information_schema`, and `SHOW CREATE TABLE` queries. No `INSERT`, `UPDATE`, `DELETE`, `ALTER`, `DROP`, or `CREATE` statement was run against the live database. No corrected `schema.sql` was written because the structural DDL is valid and matches live; the actionable mismatches are ORM type mapping and database/runtime collation/timezone policy, which need explicit decisions rather than a silent production DDL change.
