\# 🚀 StartupPrediction

\### Machine Learning Framework for Identifying High-Potential Startup Incubation Districts Across India



<p align="center">



!\[Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge\&logo=python\&logoColor=white)

!\[Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Random\_Forest-F7931E?style=for-the-badge\&logo=scikitlearn\&logoColor=white)

!\[Pandas](https://img.shields.io/badge/Pandas-Data\_Analysis-150458?style=for-the-badge\&logo=pandas\&logoColor=white)

!\[Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-11557C?style=for-the-badge)

!\[License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)



</p>



\---



\## 📌 Overview



\*\*StartupPrediction\*\* is a machine learning project that predicts the startup ecosystem potential of Indian districts using demographic, educational, and industrial indicators.



The model is trained using district-level data from \*\*Uttar Pradesh\*\* and generalizes the learned relationships to districts across India. The generated rankings can assist in identifying promising \*\*Tier-2\*\* and \*\*Tier-3\*\* locations for startup incubator establishment.



\---



\## 🎯 Objectives



\- Predict startup potential of Indian districts

\- Rank Tier-2 and Tier-3 districts

\- Understand which socio-economic indicators influence startup growth

\- Generate actionable insights through machine learning



\---



\# 🏗️ Project Pipeline



```text

&#x20;                 Uttar Pradesh Dataset

&#x20;                          │

&#x20;                          ▼

&#x20;                Data Cleaning \& Processing

&#x20;                          │

&#x20;                          ▼

&#x20;                 Feature Standardization

&#x20;                          │

&#x20;                          ▼

&#x20;             Random Forest Regression Model

&#x20;                          │

&#x20;                          ▼

&#x20;             Feature Importance Analysis

&#x20;                          │

&#x20;                          ▼

&#x20;            India District Prediction Dataset

&#x20;                          │

&#x20;                          ▼

&#x20;               Startup Potential Prediction

&#x20;                          │

&#x20;                          ▼

&#x20;          Tier Classification \& District Ranking

```



\---



\# 📊 Features Used



| Feature | Description |

|----------|-------------|

| 🎓 Colleges | Number of educational institutions |

| 🏭 MSMEs | Micro, Small \& Medium Enterprises |

| 👥 Population | District Population |

| 📚 Literacy Rate | Literacy Percentage |



\---



\# 🤖 Machine Learning Model



| Item | Value |

|------|-------|

| Model | Random Forest Regressor |

| Framework | Scikit-Learn |

| Scaling | StandardScaler |

| Prediction Target | Startup Potential Score |



\---



\# 📈 Results



The model produces:



\- Startup potential score for every district

\- Tier-wise district classification

\- Feature importance analysis

\- Ranked list of high-potential districts



\---



\## ⭐ Top Ranked Tier-2 / Tier-3 Districts



| Rank | District |

|------|----------|

| 1 | Lucknow |

| 2 | Howrah |

| 3 | Patna |

| 4 | Madurai |

| 5 | Gautam Buddha Nagar |

| 6 | Medchal–Malkajgiri |

| 7 | Raigad |

| 8 | Satara |

| 9 | Faridabad |

| 10 | Bhopal |



\---



\# 📉 Feature Importance



The Random Forest model identified the following relative importance of input features.



<p align="center">

<img src="outputs/feature\_importance.png" width="700">

</p>



\---



\# 🗺️ District Ranking Visualization



<p align="center">

<img src="outputs/top\_tier2\_tier3\_districts.png" width="900">

</p>



\---



\# 📂 Repository Structure



```text

StartupPrediction

│

├── data/

│   ├── india\_data.csv

│   ├── up\_data.csv

│   ├── up\_newdata.csv

│   └── up\_predictions.csv

│

├── notebooks/

│   └── meity.ipynb

│

├── outputs/

│   ├── feature\_importance.csv

│   ├── feature\_importance.png

│   ├── india\_tier2\_tier3\_ranked.csv

│   ├── predicted\_startup\_potential\_india.csv

│   └── top\_tier2\_tier3\_districts.png

│

├── src/

│   └── india\_tiered\_incubator\_potential.py

│

├── README.md

├── requirements.txt

├── LICENSE

└── .gitignore

```



\---



\# 🚀 Getting Started



Clone the repository



```bash

git clone https://github.com/arushmangalambajpai/StartupPrediction.git

```



Install dependencies



```bash

pip install -r requirements.txt

```



Run the project



```bash

python src/india\_tiered\_incubator\_potential.py

```



Or explore the notebook



```text

notebooks/meity.ipynb

```



\---



\# 📦 Outputs



The project generates:



\- 📊 District startup potential predictions

\- 📈 Feature importance scores

\- 🏆 Ranked Tier-2 and Tier-3 districts

\- 📉 Visualizations for analysis



\---



\# 🔮 Future Improvements



\- Incorporate additional socio-economic indicators

\- Evaluate alternative regression models (e.g., XGBoost, LightGBM)

\- Add geospatial visualization of district rankings

\- Develop an interactive dashboard for decision support



\---



\# 👨‍💻 Author



\## \*\*Arush Mangalam Bajpai\*\*



Electrical \& Electronics Engineering  

BITS Pilani



GitHub: \*\*https://github.com/arushmangalambajpai\*\*



\---



\# ⭐ If you found this project useful, consider giving it a star!

