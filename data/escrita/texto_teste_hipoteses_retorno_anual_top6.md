As seis estratégias foram avaliadas com base em 21 retornos anuais por estratégia, abrangendo os anos de 2005 a 2025. O retorno de cada ano foi obtido pela composição dos retornos mensais disponíveis no respectivo ano. Inicialmente, a normalidade das distribuições foi examinada individualmente por meio do teste de Shapiro–Wilk, adotando-se nível de significância de 5%.

A tabela a seguir apresenta, para cada estratégia, a estatística W, o p-valor e a decisão do teste de Shapiro–Wilk.

| Estratégia | Estatística W do Shapiro–Wilk | p-valor | Decisão a 5% |
|---|---:|---:|---|
| Random Forest \| J75 \| target 2% \| MV | 0,9179 | 0,0786 | Não rejeita H0 de normalidade |
| Precision \| target 2% \| MV | 0,7966 | 0,0006 | Rejeita H0 de normalidade |
| Random Forest \| J60 \| target 2% \| MV | 0,8365 | 0,0025 | Rejeita H0 de normalidade |
| Random Forest \| J90 \| target 2% \| MV | 0,8468 | 0,0037 | Rejeita H0 de normalidade |
| Ensemble total \| target 2% \| MV | 0,8409 | 0,0030 | Rejeita H0 de normalidade |
| Ensemble parcial \| target 2% \| MV | 0,8789 | 0,0139 | Rejeita H0 de normalidade |

Os resultados indicaram rejeição da hipótese nula de normalidade para as estratégias Precision | target 2% | MV; Random Forest | J60 | target 2% | MV; Random Forest | J90 | target 2% | MV; Ensemble total | target 2% | MV; Ensemble parcial | target 2% | MV. Para a estratégia Random Forest | J75 | target 2% | MV, não houve evidência estatística suficiente para rejeitar a hipótese de normalidade. Como pelo menos uma das séries rejeitou a hipótese de normalidade, adotou-se uma abordagem não paramétrica para a comparação dos retornos anuais.

Para a análise global, foi utilizado o teste de Kruskal–Wallis. A hipótese nula estabelece que não existem diferenças estatisticamente significativas entre as distribuições dos retornos anuais das estratégias, enquanto a hipótese alternativa estabelece que pelo menos uma delas apresenta comportamento distinto. O teste apresentou estatística H = 1,1886 e p-valor de 0,9460. Considerando o nível de significância de 5%, não se rejeitou a hipótese nula, não havendo evidência estatística suficiente para afirmar a existência de diferenças entre as distribuições dos retornos anuais das seis estratégias analisadas.

Como não houve rejeição da hipótese nula no teste global, não foram realizadas as comparações múltiplas por meio do pós-teste de Dunn.

O teste de Kruskal–Wallis baseia-se na ordenação conjunta das observações em postos e sua interpretação não se restringe à comparação de médias. No presente estudo, o elevado p-valor observado não forneceu evidência estatística suficiente para identificar diferenças entre as distribuições dos retornos anuais das estratégias analisadas.
