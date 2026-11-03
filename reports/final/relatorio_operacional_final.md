# Relatório operacional final

## Resumo executivo

- Data de corte: **25/10/2026**
- Snapshot do MySQL: **3.476 registros**
- Modelo operacional: **Suavização exponencial simples**
- Critério de seleção: menor MAE no walk-forward
- Métricas de validação: MAE **24,5237**, RMSE **44,3115** e MAPE **14,0787%**
- Previsão total: **4.441 unidades**
- Recomendação total: **4.441 unidades**
- Redução por capacidade: **0 unidades**
- Fonte da capacidade: **historical_max** — configuração provisória
- Solver: **highs-ds**

## Ranking revalidado dos modelos

| Posição | Modelo | MAE | RMSE | MAPE (%) |
| --- | --- | --- | --- | --- |
| 1 | Suavização exponencial simples | 24,5237 | 44,3115 | 14,0787 |
| 2 | Naive (última ocorrência) | 25,0222 | 45,4733 | 16,0927 |
| 3 | Média móvel (2 ocorrências) | 26,1722 | 48,5695 | 14,6141 |
| 4 | Média móvel (4 ocorrências) | 26,7111 | 51,9030 | 14,2120 |
| 5 | Média móvel (3 ocorrências) | 28,0667 | 54,4298 | 14,6887 |
| 6 | MLP global | 28,5603 | 63,8717 | 24,5917 |
| 7 | Regressão linear global | 37,6586 | 53,8341 | 91,2807 |

## Contexto informado para as próximas feiras

_O modelo líder não exigiu contexto futuro._

## Capacidades utilizadas

| Produção | Feiras | Datas | Média | Capacidade | Data do máximo |
| --- | --- | --- | --- | --- | --- |
| terça-feira | QUA | 22 | 546,32 | 610 | 13/10/2026 |
| quarta-feira | QUI | 22 | 888,45 | 1.448 | 08/07/2026 |
| sexta-feira | SAB_C + SAB_E | 22 | 1.684,14 | 1.780 | 03/07/2026 |
| sábado | DOM_C + DOM_E | 22 | 1.747,68 | 1.883 | 19/09/2026 |

> As capacidades são máximos observados no histórico e não medições físicas definitivas.

## Recomendação por dia de produção

| Data | Dia | Feiras | Previsão | Capacidade | Recomendação | Redução | Atendimento |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 27/10/2026 | terça-feira | QUA | 486 | 610 | 486 | 0 | 100,00% |
| 28/10/2026 | quarta-feira | QUI | 765 | 1.448 | 765 | 0 | 100,00% |
| 30/10/2026 | sexta-feira | SAB_C + SAB_E | 1.517 | 1.780 | 1.517 | 0 | 100,00% |
| 31/10/2026 | sábado | DOM_C + DOM_E | 1.673 | 1.883 | 1.673 | 0 | 100,00% |

## Recomendação por feira

| Venda | Feira | Previsão | Recomendação | Redução | Atendimento |
| --- | --- | --- | --- | --- | --- |
| 28/10/2026 | QUA | 486 | 486 | 0 | 100,00% |
| 29/10/2026 | QUI | 765 | 765 | 0 | 100,00% |
| 31/10/2026 | SAB_C | 712 | 712 | 0 | 100,00% |
| 31/10/2026 | SAB_E | 805 | 805 | 0 | 100,00% |
| 01/11/2026 | DOM_C | 1.035 | 1.035 | 0 | 100,00% |
| 01/11/2026 | DOM_E | 638 | 638 | 0 | 100,00% |

## Maiores ajustes por capacidade

_Nenhum registro._

O plano detalhado por produto está disponível em `plano_producao_operacional.csv`.

## Premissas, decisões e limitações

- **LIMITAÇÃO — Demanda possivelmente censurada:** 2607 registros (75.00%) podem representar vendas limitadas pela produção disponível.
- **LIMITAÇÃO — Capacidade provisória:** A capacidade usa o maior volume histórico por grupo e não representa uma medição física definitiva.
- **PREMISSA — Contexto futuro:** O modelo líder não exigiu clima ou feriado futuro.
- **DECISÃO — Critério de seleção do modelo:** Suavização exponencial simples foi escolhido pelo menor MAE. O menor RMSE pertence a Suavização exponencial simples. O menor MAPE pertence a Suavização exponencial simples.
- **PREMISSA — Validade do snapshot:** Modelo líder, previsões, proporções e capacidades devem ser recalculados após novas inserções no MySQL.

## Validação da consolidação

Foram aprovadas **12 de 12** verificações da consolidação final.

## Decisão operacional

A recomendação apresentada utiliza o modelo líder revalidado no snapshot atual, distribui a previsão pelas participações históricas dos produtos e aplica o limite operacional por meio do dual Simplex. Uma nova execução deve ser realizada sempre que o banco de dados ou as premissas futuras forem atualizados.

## Auditoria diagnóstica das previsões

A comparação por série é diagnóstica: não escolhe outro modelo nem limita quantidades automaticamente. A faixa empírica de vendas não é um intervalo probabilístico, uma capacidade física ou uma prova de bug. Vendas e produção são registradas separadamente.

Nenhuma série foi sinalizada pelas regras exploratórias; isso não garante acurácia futura.

Evidências atuais e métricas por série: `reports/audit/`.
