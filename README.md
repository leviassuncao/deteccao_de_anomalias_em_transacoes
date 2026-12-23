# Detecção de Anomalias em Transações com Cartão de Crédito

Projeto em Python desenvolvido no Google Colab para detectar fraudes em transações financeiras em uma base altamente desbalanceada.

## O problema e o desbalanceamento
A base `creditcard.csv` (lida diretamente pela URL) possui cerca de **99,83%** de transações normais (`Class = 0`) e apenas **0,17%** de fraudes (`Class = 1`). Por isso, a acurácia engana: o foco da avaliação foi **precision, recall e F1-score da classe de fraude (`1`)**.

## Preparação dos dados
- Transformação logarítmica do valor (`Amount_log` com `np.log1p`) e padronização (`Amount_scaled` com `StandardScaler`).
- Divisão treino/teste (70%/30%) com `stratify=y` para manter a proporção de fraudes.
- Testes de balanceamento com Undersampling e Oversampling (`SMOTE`).

## Comparação dos modelos (classe de fraude `1`)
| Modelo | Precision | Recall | F1-score |
|--------|-----------|--------|----------|
| Logistic Regression (limiar 0.5) | 0.87 | 0.66 | 0.75 |
| Logistic Regression (limiar 0.3) | 0.85 | 0.71 | 0.77 |
| Random Forest (`class_weight="balanced"`) | 0.84 | 0.76 | 0.79 |
| XGBoost (`scale_pos_weight=10`) | 0.94 | 0.78 | 0.85 |

- **AUC da Regressão Logística:** `0.93`.
- **Ajuste de limiar:** baixar de `0.5` para `0.3` na Regressão Logística aumentou o recall de `0.66` para `0.71`.
- **GridSearchCV (XGBoost, métrica `recall`):** melhores parâmetros `{'max_depth': 5, 'n_estimators': 100}`.

## Explicabilidade
- Gráfico de importância das variáveis do XGBoost e análise com **SHAP** (`shap.plots.bar`) para visualizar as variáveis que mais influenciaram as previsões.

## Como executar
Abra o notebook no Google Colab e execute as células em ordem. O dataset é carregado diretamente pela URL.
