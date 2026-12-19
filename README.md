# MUC03 – PO Line Item Matching

### Order Entry Automation for an Industrial Supplies Distributor

![Python](https://img.shields.io/badge/Python-3.x-blue) ![NLP](https://img.shields.io/badge/Domain-NLP-purple) ![CatBoost](https://img.shields.io/badge/Model-CatBoost-orange) ![Jupyter](https://img.shields.io/badge/Notebook-Jupyter-orange)

## 1. Project Overview

This project develops a hybrid Natural Language Processing (NLP) and machine learning system to match purchase order line items with the appropriate product SKUs in an industrial supplies catalogue. It combines traditional text retrieval, semantic embeddings, technical attribute extraction and CatBoost re-ranking to recommend products and route orders for automatic entry or human review.

## 2. Business Problem

Industrial distributors receive purchase orders containing inconsistent descriptions, abbreviations, customer-specific part numbers and incomplete technical specifications. Manual matching is time-consuming and can lead to incorrect product selections.

The project scenario involves approximately 41,700 monthly order lines, two minutes of manual entry per line, a historical wrong-shipment rate of 2.2%, and 25,000 pending order lines.

## 3. Project Objectives

- Identify major product matching challenges through exploratory data analysis.
- Compare TF-IDF and Sentence Transformer retrieval using Top-1 and Top-5 accuracy.
- Compare local Ollama and hosted Gemini LLMs for technical attribute extraction.
- Improve SKU matching using hybrid retrieval and CatBoost re-ranking.
- Maximize automation coverage while targeting an incorrect automated matching rate of 2% or less.
- Estimate manual processing hours saved.
- Generate SKU predictions and routing decisions for all 25,000 pending orders.

## 4. Solution Architecture

```mermaid
flowchart TD
    A[Purchase Order Description] --> B[Text Preprocessing]
    B --> C[TF-IDF Retrieval]
    B --> D[Semantic Retrieval]
    B --> E[Customer Cross-Reference]
    B --> F[Historical Matching]
    C --> G[Hybrid Candidate Pool]
    D --> G
    E --> G
    F --> G
    B --> H[Rule-Based Attribute Extraction]
    I[Ollama vs Gemini Evaluation] -. Informs extraction strategy .-> H
    H --> J[Candidate Feature Engineering]
    G --> J
    J --> K[CatBoost Re-ranking]
    K --> L[Best SKU and Confidence Score]
    L --> M{Test gate passed and score meets threshold?}
    M -->|Yes| N[Automatic Entry]
    M -->|No| O[Human Review]
    N --> P[Final Prediction CSV]
    O --> P
```

## 5. Dataset Description

| Dataset | Description |
|---|---|
| `MUC03_Catalogue.csv` | Product SKUs, descriptions and technical specifications; approximately 15,351 products |
| `MUC03_Order_Lines.csv` | 250,000 order lines, including 225,000 matched and 25,000 pending records |
| `MUC03_Customer_Cross_Reference.csv` | Customer-specific part numbers mapped to catalogue SKUs |
| `MUC03_Attribute_Gold_Set.csv` | 1,000 reference records for evaluating attribute extraction |

The six evaluated technical attributes are product type, material, size, length, grade and finish. Missing attributes are represented as `NOT STATED` in the extraction workflow. Pending order labels are intentionally unavailable.

## 6. Implementation Phases

The notebook is organized into 12 phases and 110 planned cells.

| Phase | Description | Cells |
|---|---|---:|
| 1 | DBIM Canvas | 1–3 |
| 2 | Data Loading and Initial Inspection | 4–12 |
| 3 | Exploratory Data Analysis | 13–27 |
| 4 | Text Cleaning and Preprocessing | 28–36 |
| 5 | Time-Based Data Splitting | 37–42 |
| 6 | Customer Cross-Reference and Historical Matching | 43–49 |
| 7 | TF-IDF and Sentence Transformer Baselines | 50–63 |
| 8 | LLM Attribute Extraction and Comparison | 64–76 |
| 9 | Candidate Retrieval and Feature Engineering | 77–86 |
| 10 | CatBoost Classifier and Improved Matcher | 87–95 |
| 11 | Confidence Threshold and Business Impact | 96–103 |
| 12 | Pending Predictions and Recommendation | 104–110 |

## 7. Technology Stack

| Component | Technology |
|---|---|
| Programming | Python |
| Development | VS Code, Jupyter Notebook |
| Data processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Text retrieval | Scikit-learn TF-IDF, cosine similarity |
| Semantic embeddings | Sentence Transformers (`all-MiniLM-L6-v2`), PyTorch |
| Local LLM | Ollama (`llama3.2:3b`) |
| Hosted LLM | Google Gemini API (configurable model) |
| Machine learning | CatBoost Classifier |
| Configuration | python-dotenv, JSON |
| API communication | Requests |

## 8. Methodology

### Text preprocessing and retrieval

Normalize descriptions, expand known abbreviations and standardize measurement notation. Retrieve the top five catalogue candidates independently using character-level TF-IDF and sentence embeddings. Combine these candidates with available customer cross-reference and historical matches.

### LLM attribute extraction

Evaluate local Ollama and hosted Gemini models on a common subset of the gold reference set, measuring attribute accuracy, invented attributes, valid JSON responses, processing time and estimated API cost. The scalable matching pipeline uses rule-based extraction rather than sending every order line to an LLM.

### Feature engineering and re-ranking

Generate candidate-level features from retrieval scores, ranks, historical matching evidence and technical attribute comparisons. Train CatBoost on a reproducible sample of up to 30,000 training order lines to distinguish correct and incorrect candidates. Rank candidates by their predicted matching scores.

### Chronological evaluation

Use earlier matched orders for training, October 2026 for validation and November 2026 onward for testing. Historical matching features use earlier training records to reduce target leakage. Pending orders remain separate from supervised training.

### Confidence-based automation

Select the threshold that maximizes validation automation coverage while maintaining an observed incorrect matching rate of 2% or less. Evaluate the fixed threshold on unseen test data. If the test requirement is not demonstrated, route all pending orders to human review.

## 9. Installation and Setup

Clone your repository and open its folder in VS Code. Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
python -m pip install pandas numpy matplotlib seaborn scikit-learn catboost requests python-dotenv tqdm ipykernel
python -m pip install torch
python -m pip install sentence-transformers==5.1.0 transformers==4.55.4 huggingface-hub==0.34.4
python -m ipykernel install --user --name muc03 --display-name "Python (MUC03)"
```

For NVIDIA GPU acceleration, install a compatible CUDA-enabled PyTorch build instead of the default build if necessary. CPU execution is also possible; set CatBoost's `task_type` to `CPU` if GPU training fails.

Install Ollama from its official website and download the local model:

```bash
ollama pull llama3.2:3b
```

Ensure Ollama is running locally before executing the LLM evaluation phase.

Create a local `.env` file for Gemini configuration:

```dotenv
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=your_available_gemini_model
```

Choose a Gemini model available to your API account. API availability, rate limits and pricing may vary. Update the notebook's dataset folder and `.env` paths to match your machine. Select the `Python (MUC03)` kernel and execute the notebook cells sequentially.

## 10. Model Evaluation

| Metric | Purpose |
|---|---|
| Top-1 accuracy | Correct SKU ranked first |
| Top-5 accuracy | Correct SKU among the first five candidates |
| Candidate recall | Correct SKU available anywhere in the candidate pool |
| Precision, recall, F1 | Candidate classification performance |
| ROC-AUC and average precision | Candidate discrimination performance |
| Automation coverage | Percentage of orders routed to automatic entry |
| Incorrect automated matching rate | Incorrect predictions among automatic orders |
| Monthly hours saved | Estimated gross reduction in manual entry time |

Actual metrics are generated when the notebook is executed. Refer to `final_test_model_comparison.csv`, `automation_performance_comparison.csv` and `final_kpi_dashboard.csv` for measured results. The 2% error limit is a target, not a claimed achieved result.

## 11. Final Output

The notebook generates `MUC03_Pending_Predictions.csv` with 25,000 expected rows and exactly three columns:

| line_id | predicted_sku | route |
|---|---|---|
| LINE001 | SKU10021 | auto |
| LINE002 | SKU10342 | human |

*Illustrative values only.*

- `auto`: Meets the selected confidence threshold and the test automation gate.
- `human`: Requires manual verification.

The final validation checks row count, unique line IDs, valid catalogue SKUs, missing values and routing labels.

## 12. Business Impact

The solution aims to reduce repetitive manual order entry, improve product matching consistency and prioritize uncertain orders for human review.

```text
Current monthly hours = Monthly order volume × Manual entry seconds / 3600
Estimated gross hours saved = Current monthly hours × Automation coverage fraction
```

Savings estimates assume automatic orders require no routine manual entry and reviewed orders retain their original manual processing time. Maintenance, monitoring and error correction costs are excluded. Matching error is a proxy for potential shipment error, not a measured operational shipment outcome.

## 13. Suggested Repository Structure

```text
MUC03-PO-Line-Item-Matching/
├── README.md
├── .gitignore
├── .env.example
├── MUC03.ipynb
├── data/                         # Local datasets, if sharing is permitted
├── catboost_product_matcher.cbm
├── model_features.json
├── automation_threshold_config.json
├── final_test_model_comparison.csv
├── llm_performance_comparison.csv
├── business_impact_analysis.csv
├── final_kpi_dashboard.csv
├── MUC03_Pending_Predictions.csv
├── final_submission_validation.csv
└── MUC03_Final_Project_Conclusion.txt
```

This is a suggested layout; rename the notebook or adjust paths to match the actual repository. The trained classifier alone is not a standalone deployment package: the retrieval models, catalogue, preprocessing and feature-generation pipeline are also required.

## 14. Limitations and Future Enhancements

- Pending order accuracy cannot be directly measured without verified labels.
- Model confidence scores are not guaranteed calibrated probabilities.
- Synthetic dataset results require real-world validation before deployment.
- LLM evaluation may be limited by API quotas and completed gold-set records.
- Future improvements include ERP integration, improved attribute extraction, expanded customer mappings, feedback-driven retraining and drift monitoring.

## 15. Conclusion

The proposed hybrid NLP system combines retrieval, technical attribute extraction and machine learning to recommend catalogue SKUs. Confidence-based routing balances automation coverage with matching reliability. A controlled pilot is recommended only if the independent test gate is passed.

## Acknowledgement

Developed as part of the MUC03 NLP use case at Calibo AI Academy.

---

**Repository safety:** Never commit `.env`, API keys, virtual environments or model caches. Share datasets and generated predictions only if authorized. Review large generated files before pushing to GitHub.
