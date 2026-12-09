# Sistema Inteligente de Previsão de Demanda e Recomendação de Produção para uma Pastelaria

O sistema integra **séries temporais, métodos de previsão e programação linear** para apoiar o planejamento da produção da Pastéis Miyata. O histórico de vendas do MySQL é organizado em 18 séries temporais, uma para cada combinação de categoria e feira.

Para prever as vendas das próximas feiras, o sistema compara sete modelos: Naive, médias móveis de duas, três e quatro ocorrências, suavização exponencial simples, regressão linear e uma **rede neural MLP** (*Multilayer Perceptron*). Os modelos são avaliados em ordem cronológica, e aquele com o menor erro médio absoluto (MAE) é usado para gerar a previsão.

Depois, a previsão de cada categoria é distribuída entre os sabores conforme sua participação nas vendas históricas. Essas quantidades servem de entrada para um problema de **programação linear**, resolvido pelo **método Simplex**. O resultado é um plano que indica **quanto produzir de cada sabor para cada feira**, respeitando a capacidade estimada de produção e os produtos vendidos em cada local.

## Como executar

### 1. Prepare o ambiente

Você precisa de **Python** (use Python 3.12 como referência), **Git** e acesso a um **MySQL com o esquema e o histórico do projeto já carregados**. O programa consulta o banco e grava os resultados em arquivos locais. O repositório contém exemplos de relatórios, mas não inclui a carga SQL da base. Para reproduzir uma execução, importe separadamente uma base compatível com as [consultas do sistema](database/queries.py).

Se ainda não tiver o projeto na sua máquina:

```sh
git clone https://github.com/viniciusyy/Previsao-de-Demanda-e-Recomenda-o-de-Producao.git
cd Previsao-de-Demanda-e-Recomenda-o-de-Producao
```

No **Windows (PowerShell)**:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

No **macOS ou Linux**:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Configure o MySQL

Na primeira configuração, copie `.env.example` para `.env` na raiz do projeto. No PowerShell, use `Copy-Item .env.example .env`; no macOS ou Linux, use `cp .env.example .env`. Edite a cópia com os dados do seu banco:

```dotenv
DB_HOST=127.0.0.1
DB_PORT=3306
DB_NAME=pasteis_miyata
DB_USER=seu_usuario
DB_PASSWORD=sua_senha
```

Os valores acima são exemplos. A conta do MySQL precisa ter permissão de leitura nas tabelas `feiras`, `categorias`, `produtos`, `operacoes` e `registros_producao`. Mantenha as credenciais no `.env`, que é ignorado pelo Git.

A base deve conter as seis feiras, as categorias `Comum`, `Especial` e `Doce`, e o catálogo de 27 produtos. Para a validação atual, são necessárias pelo menos **15 ocorrências históricas por série de categoria e feira**, com o mesmo número de observações utilizáveis em cada uma das 18 séries. As quatro primeiras ocorrências de cada série formam o histórico inicial dos atributos; das observações restantes, a primeira rodada precisa de pelo menos seis para treino e a avaliação usa as cinco mais recentes.

### 3. Gere o plano

```sh
python main.py
```

O terminal mostra a data de corte, o ranking de modelos, as verificações do plano e os arquivos gerados. Se **MLP** ou **regressão linear** for o modelo selecionado, informe o clima esperado e se haverá feriado em cada feira. Caso haja feriado, informe também seu nome. A suavização exponencial, as médias móveis e o Naive geram a previsão a partir do histórico, sem pedir esse contexto.

Ao terminar, abra o [plano de produção](reports/final/plano_producao_operacional.csv) e confira as datas e as linhas sinalizadas como `REVISAR`. O calendário parte da última data de venda disponível na base. Se o histórico estiver atrasado, atualize os lançamentos de cada feira e execute de novo antes de usar o plano. Guarde uma cópia separada dos relatórios e figuras que quiser manter para o TCC, pois uma nova execução atualiza os arquivos de saída com os mesmos nomes.

## Como o sistema funciona

1. **Dados.** Consulta quantidades produzidas, vendidas e de sobra, datas, clima e feriado. Verifica a integridade da base e identifica possíveis casos de demanda censurada quando toda a produção de um item é vendida.
2. **Previsão.** Agrega as vendas em **18 séries de categoria e feira** (3 categorias × 6 feiras). Prepara defasagens de 1 a 3 ocorrências e médias móveis de 2, 3 e 4, usando somente ocorrências anteriores de cada série.
3. **Seleção.** Compara sete modelos: Naive, três médias móveis, suavização exponencial simples, regressão linear global e MLP global. A validação temporal usa janela expansiva (*walk-forward*), com cinco rodadas e 18 previsões de teste por rodada. O menor **MAE** define o líder, com desempate por RMSE e MAPE. O MAE é expresso em unidades de pastel por previsão de categoria e feira. O líder pode mudar com a atualização dos dados.
4. **Distribuição.** Divide a previsão de cada categoria entre os produtos de acordo com sua participação nas vendas históricas da feira. O arredondamento pelo método dos maiores restos preserva o total previsto da categoria. Das 162 combinações de produto e feira, quatro são mantidas em zero: Frango e Escarola sem bacon em `SAB_E` e `DOM_E`.
5. **Recomendação.** Aplica programação linear via `scipy.optimize.linprog` com o dual Simplex do HiGHS (`highs-ds`). A capacidade padrão de cada grupo é o maior volume produzido em uma data do histórico. Se a capacidade comporta a previsão do grupo, a recomendação mantém as mesmas quantidades. Se não comporta, o sistema reduz o total preservando a proporção entre os itens na solução contínua e ajusta o arredondamento para unidades inteiras.

### Calendário da operação

| Feira | Produção | Venda |
| --- | --- | --- |
| `QUA` | Terça-feira | Quarta-feira |
| `QUI` | Quarta-feira | Quinta-feira |
| `SAB_C` e `SAB_E` | Sexta-feira | Sábado |
| `DOM_C` e `DOM_E` | Sábado | Domingo |

Os códigos `C` e `E` representam locais distintos. As duas feiras de sábado compartilham a capacidade da produção de sexta-feira; as duas de domingo compartilham a de sábado.

## Arquivos gerados

| Arquivo ou pasta | Conteúdo |
| --- | --- |
| [`reports/final/plano_producao_operacional.csv`](reports/final/plano_producao_operacional.csv) | Plano para consulta: datas, feira, produto, previsão e quantidade recomendada. Mostra apenas itens permitidos com recomendação positiva. |
| [`reports/final/resumo_execucao_final.csv`](reports/final/resumo_execucao_final.csv) | Recorte de dados, modelo selecionado, métricas de validação e totais previstos e recomendados. |
| [`reports/final/relatorio_operacional_final.md`](reports/final/relatorio_operacional_final.md) | Relatório com ranking, previsão, capacidade, plano e limitações. |
| `reports/forecasts/` | Previsões separadas por categoria e por produto, além das proporções usadas na distribuição. |
| `reports/recommendations/` | Recomendação detalhada, incluindo as combinações com quantidade zero. |
| `reports/audit/` | Histórico usado e alertas por série, com os motivos para revisão. |
| `reports/tables/` e `reports/experiments/` | Tabelas de validação, métricas e previsões usadas na comparação dos modelos. |
| `reports/figures/` | Mapas e gráficos atualizados durante a execução. A **Figura 26** (`26_previsao_produto_por_feira.png`) mostra a previsão por produto e feira **antes** do Simplex. |

No [exemplo publicado](reports/final/resumo_execucao_final.csv), com **3.634 registros** e corte em **01/11/2026**, a suavização exponencial simples foi selecionada com MAE de **23,5403**. A previsão e a recomendação somaram **4.440 unidades** para as vendas de 4 a 8 de novembro, pois a capacidade estimada foi suficiente. Esses números pertencem a esse recorte; a execução usa os dados do MySQL configurado.

## Estrutura do projeto

```text
main.py          Execução do fluxo completo
database/        Conexão e consultas ao MySQL
preprocessing/   Validação da base e engenharia de atributos
analysis/        Análise exploratória, granularidade e gráficos
evaluation/      Validação temporal dos modelos
forecasting/     Modelos, previsão operacional e distribuição por produto
optimization/    Capacidade e recomendação via Simplex
reporting/       Auditoria e consolidação do plano
reports/         Resultados gerados a cada execução
tests/           Testes automatizados
```

O projeto usa Python, pandas e NumPy para preparar os dados, scikit-learn para os modelos globais, SciPy para a otimização e Matplotlib para os gráficos. A conexão com o MySQL usa MySQL Connector/Python.

## Testes

Na raiz do projeto, com o ambiente virtual ativado:

```sh
python -c "import matplotlib; matplotlib.use('Agg'); import analysis.plots; import unittest; unittest.main(module=None, argv=['unittest', 'discover', '-s', 'tests', '-v'])"
```

O comando inicializa o Matplotlib sem abrir janelas antes de rodar a suíte. Os testes cobrem a previsão operacional, a auditoria, a otimização e a consolidação. O teste de integração simula a conexão com o MySQL; os testes não dependem do banco de produção.

## Como interpretar o plano

- A previsão estima **demanda observada**, medida pela quantidade vendida. Quando tudo é vendido, o histórico não informa quantos clientes adicionais comprariam se houvesse mais estoque.
- A capacidade histórica descreve o maior volume já registrado no grupo de produção. Use-a como referência e valide-a com as condições reais da operação.
- Os alertas ajudam a revisar valores atípicos e entradas fora da faixa histórica. Para medir o desempenho na feira e o efeito sobre as sobras, compare o plano com as quantidades efetivamente produzidas e vendidas.
