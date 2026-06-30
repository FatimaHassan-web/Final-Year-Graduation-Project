# Final-Year-Graduation-Project
# Graph Neural Network Approach for Social Media Post Influence Prediction

**SIMAD University — Faculty of Information Technology**
**Graduation Project 2026**

## Students
- Fatima Hassan Barre
- Rahma Hassan Yusuf

**Supervisor:** Abdisalam Yusuf Abdi

## Project Description
This project predicts the influence of social media posts using a 
Graph Neural Network (GNN). Posts are modeled as nodes in a graph, 
with edges connecting similar posts based on cosine similarity. 
The GCN model outperforms the Random Forest baseline with an 
R² score of 0.8232 vs 0.6971.

## Results
| Model | MAE | RMSE | R² Score |
|---|---|---|---|
| Random Forest | 2.5031 | 7.4850 | 0.6971 |
| GNN (Proposed) | 4.4422 | 15.1735 | **0.8232** |

## Tech Stack
- Python, Google Colab
- PyTorch & PyTorch Geometric
- Scikit-learn, Pandas, NumPy
- Streamlit (Web Demo)
- Ngrok (Deployment)

## Dataset
- 984 social media posts
- 11 features per post
- 80/20 train-test split

## Graph Structure
- Nodes: 984 (posts)
- Edges: 62,312 (cosine similarity > 0.5)

## How to Run
1. Open Google Colab
2. Install dependencies:
   pip install torch-geometric streamlit pyngrok
3. Run app.py with Streamlit
