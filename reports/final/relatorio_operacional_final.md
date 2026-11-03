# Relatório operacional final

## Resumo executivo

- Data de corte: **01/11/2026**
- Snapshot do MySQL: **3.634 registros**
- Modelo operacional: **Suavização exponencial simples**
- Critério de seleção: menor MAE no walk-forward
- Métricas de validação: MAE **23,5403**, RMSE **42,6847** e MAPE **12,6726%**
- Previsão total: **4.440 unidades**
- Recomendação total: **4.440 unidades**
- Redução por capacidade: **0 unidades**
- Fonte da capacidade: **historical_max** — configuração provisória
- Solver: **highs-ds**

## Ranking revalidado dos modelos

| Posição | Modelo | MAE | RMSE | MAPE (%) |
| --- | --- | --- | --- | --- |
| 1 | Suavização exponencial simples | 23,5403 | 42,6847 | 12,6726 |
| 2 | Média móvel (2 ocorrências) | 24,5333 | 45,4705 | 13,2626 |
| 3 | Média móvel (4 ocorrências) | 25,6278 | 50,2460 | 13,0841 |
| 4 | Média móvel (3 ocorrências) | 25,9667 | 50,6656 | 13,0225 |
| 5 | Naive (última ocorrência) | 26,3556 | 47,7570 | 14,9174 |
| 6 | MLP global | 29,0857 | 64,0231 | 24,5598 |
| 7 | Regressão linear global | 36,6820 | 52,4514 | 84,9189 |

## Contexto informado para as próximas feiras

_O modelo líder não exigiu contexto futuro._

## Capacidades utilizadas

| Produção | Feiras | Datas | Média | Capacidade | Data do máximo |
| --- | --- | --- | --- | --- | --- |
| terça-feira | QUA | 23 | 549,83 | 627 | 27/10/2026 |
| quarta-feira | QUI | 23 | 885,35 | 1.448 | 08/07/2026 |
| sexta-feira | SAB_C + SAB_E | 23 | 1.683,96 | 1.780 | 03/07/2026 |
| sábado | DOM_C + DOM_E | 23 | 1.749,39 | 1.883 | 19/09/2026 |

> As capacidades são máximos observados no histórico e não medições físicas definitivas.

## Recomendação por dia de produção

| Data | Dia | Feiras | Previsão | Capacidade | Recomendação | Redução | Atendimento |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 03/11/2026 | terça-feira | QUA | 485 | 627 | 485 | 0 | 100,00% |
| 04/11/2026 | quarta-feira | QUI | 753 | 1.448 | 753 | 0 | 100,00% |
| 06/11/2026 | sexta-feira | SAB_C + SAB_E | 1.520 | 1.780 | 1.520 | 0 | 100,00% |
| 07/11/2026 | sábado | DOM_C + DOM_E | 1.682 | 1.883 | 1.682 | 0 | 100,00% |

## Recomendação por feira

| Venda | Feira | Previsão | Recomendação | Redução | Atendimento |
| --- | --- | --- | --- | --- | --- |
| 04/11/2026 | QUA | 485 | 485 | 0 | 100,00% |
| 05/11/2026 | QUI | 753 | 753 | 0 | 100,00% |
| 07/11/2026 | SAB_C | 719 | 719 | 0 | 100,00% |
| 07/11/2026 | SAB_E | 801 | 801 | 0 | 100,00% |
| 08/11/2026 | DOM_C | 1.044 | 1.044 | 0 | 100,00% |
| 08/11/2026 | DOM_E | 638 | 638 | 0 | 100,00% |

## Maiores ajustes por capacidade

_Nenhum registro._

O plano detalhado por produto está disponível em `plano_producao_operacional.csv`.

## Premissas, decisões e limitações

- **LIMITAÇÃO — Demanda possivelmente censurada:** 2722 registros (74.90%) podem representar vendas limitadas pela produção disponível.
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
