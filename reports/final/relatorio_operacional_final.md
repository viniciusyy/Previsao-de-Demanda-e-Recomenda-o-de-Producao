# Relatório operacional final

## Resumo executivo

- Data de corte: **18/10/2026**
- Snapshot do MySQL: **3.318 registros**
- Modelo operacional: **Média móvel (4 ocorrências)**
- Critério de seleção: menor MAE no walk-forward
- Métricas de validação: MAE **27,5417**, RMSE **54,0061** e MAPE **13,8470%**
- Previsão total: **4.600 unidades**
- Recomendação total: **4.600 unidades**
- Redução por capacidade: **0 unidades**
- Fonte da capacidade: **historical_max** — configuração provisória
- Solver: **highs-ds**

## Ranking revalidado dos modelos

| Posição | Modelo | MAE | RMSE | MAPE (%) |
| --- | --- | --- | --- | --- |
| 1 | Média móvel (4 ocorrências) | 27,5417 | 54,0061 | 13,8470 |
| 2 | MLP global | 28,3305 | 62,7395 | 24,0542 |
| 3 | Suavização exponencial simples | 29,1926 | 54,3187 | 14,2144 |
| 4 | Média móvel (2 ocorrências) | 30,2889 | 59,0821 | 14,7319 |
| 5 | Média móvel (3 ocorrências) | 30,7333 | 58,9764 | 14,7464 |
| 6 | Naive (última ocorrência) | 31,9444 | 65,4946 | 16,8033 |
| 7 | Regressão linear global | 43,5948 | 62,2265 | 96,5086 |

## Contexto informado para as próximas feiras

_O modelo líder não exigiu contexto futuro._

## Capacidades utilizadas

| Produção | Feiras | Datas | Média | Capacidade | Data do máximo |
| --- | --- | --- | --- | --- | --- |
| terça-feira | QUA | 21 | 544,10 | 610 | 13/10/2026 |
| quarta-feira | QUI | 21 | 890,52 | 1.448 | 08/07/2026 |
| sexta-feira | SAB_C + SAB_E | 21 | 1.684,05 | 1.780 | 03/07/2026 |
| sábado | DOM_C + DOM_E | 21 | 1.750,38 | 1.883 | 19/09/2026 |

> As capacidades são máximos observados no histórico e não medições físicas definitivas.

## Recomendação por dia de produção

| Data | Dia | Feiras | Previsão | Capacidade | Recomendação | Redução | Atendimento |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 20/10/2026 | terça-feira | QUA | 483 | 610 | 483 | 0 | 100,00% |
| 21/10/2026 | quarta-feira | QUI | 780 | 1.448 | 780 | 0 | 100,00% |
| 23/10/2026 | sexta-feira | SAB_C + SAB_E | 1.588 | 1.780 | 1.588 | 0 | 100,00% |
| 24/10/2026 | sábado | DOM_C + DOM_E | 1.749 | 1.883 | 1.749 | 0 | 100,00% |

## Recomendação por feira

| Venda | Feira | Previsão | Recomendação | Redução | Atendimento |
| --- | --- | --- | --- | --- | --- |
| 21/10/2026 | QUA | 483 | 483 | 0 | 100,00% |
| 22/10/2026 | QUI | 780 | 780 | 0 | 100,00% |
| 24/10/2026 | SAB_C | 727 | 727 | 0 | 100,00% |
| 24/10/2026 | SAB_E | 861 | 861 | 0 | 100,00% |
| 25/10/2026 | DOM_C | 1.081 | 1.081 | 0 | 100,00% |
| 25/10/2026 | DOM_E | 668 | 668 | 0 | 100,00% |

## Maiores ajustes por capacidade

_Nenhum registro._

O plano detalhado por produto está disponível em `plano_producao_operacional.csv`.

## Premissas, decisões e limitações

- **LIMITAÇÃO — Demanda possivelmente censurada:** 2478 registros (74.68%) podem representar vendas limitadas pela produção disponível.
- **LIMITAÇÃO — Capacidade provisória:** A capacidade usa o maior volume histórico por grupo e não representa uma medição física definitiva.
- **PREMISSA — Contexto futuro:** O modelo líder não exigiu clima ou feriado futuro.
- **DECISÃO — Critério de seleção do modelo:** Média móvel (4 ocorrências) foi escolhido pelo menor MAE. O menor RMSE pertence a Média móvel (4 ocorrências). O menor MAPE pertence a Média móvel (4 ocorrências).
- **PREMISSA — Validade do snapshot:** Modelo líder, previsões, proporções e capacidades devem ser recalculados após novas inserções no MySQL.

## Validação da consolidação

Foram aprovadas **12 de 12** verificações da consolidação final.

## Decisão operacional

A recomendação apresentada utiliza o modelo líder revalidado no snapshot atual, distribui a previsão pelas participações históricas dos produtos e aplica o limite operacional por meio do dual Simplex. Uma nova execução deve ser realizada sempre que o banco de dados ou as premissas futuras forem atualizados.

## Auditoria diagnóstica das previsões

A comparação por série é diagnóstica: não escolhe outro modelo nem limita quantidades automaticamente. A faixa empírica de vendas não é um intervalo probabilístico, uma capacidade física ou uma prova de bug. Vendas e produção são registradas separadamente.

Nenhuma série foi sinalizada pelas regras exploratórias; isso não garante acurácia futura.

Evidências atuais e métricas por série: `reports/audit/`.
