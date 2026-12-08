# Pipeline intraday de 108 séries

O pipeline treina modelos de janela móvel com target fixo, gera os sinais dos ensembles e simula carteiras diárias com capital inicial de R$ 100. A máquina 1 cuida do target de 1%, a máquina 2 de 1,5% e a máquina 3 de 2%. Cada máquina produz 36 séries de forma independente. A execução de referência recalcula desde os CSVs o SVC 90 / 2% / mínima variância.

## Preparação nas três máquinas

Use o mesmo commit, Python 3.12 de 64 bits e uma instalação nova do ambiente em cada máquina. Execute os comandos na raiz do repositório. Para baixar apenas o pipeline e os dados usados nas três máquinas, faça o clone parcial abaixo com Git 2.25 ou posterior.

```sh
git clone --depth 1 --filter=blob:none --sparse https://github.com/IA-Otimizacao/selecao-portfolio.git
cd selecao-portfolio
git sparse-checkout set intraday108 dados_brutos
```

No macOS ou Linux:

```sh
python3.12 -m venv intraday108/.venv
source intraday108/.venv/bin/activate
python -m pip install -r intraday108/requirements.txt
```

No Windows, com PowerShell:

```powershell
py -3.12 -m venv intraday108/.venv
.\intraday108\.venv\Scripts\Activate.ps1
python -m pip install -r intraday108/requirements.txt
```

O clone inclui a composição histórica do Ibovespa e as 175 séries de cotações usadas na reprodução. Os arquivos ficam nestes caminhos:

```text
dados_brutos/
  ibov/ibov_completo_tratado.csv
  raw/refinitiv/<ativo>.csv
```

O pipeline verifica os SHA-256 dos 176 arquivos em cada execução. Para usar outra localização, acrescente `--dados "/caminho/para/dados_brutos"`. Para conferir só os arquivos, execute `python -m intraday108.base_referencia dados_brutos`.

## Primeiro valide o resultado de referência

Em uma máquina:

```sh
python -m intraday108 referencia
```

O comando lê os CSVs, treina diariamente o SVC 90 para o target de 2%, recalcula os pesos de mínima variância e passa pelos 5.029 pregões de 03/01/2005 a 24/04/2025. A validação exige **R$ 5.076,06 de capital e R$ 5.060,76 em caixa** ao centavo. A mesma validação roda na série correspondente da máquina 3 e na consolidação. A curva diária fica em `intraday108/saida/completo/referencia/series/SVC_90-minima_variancia.csv`.

## Execução distribuída

Em cada máquina, execute apenas o respectivo comando com o ambiente ativado.

**Máquina 1 · target de 1%**

```sh
python -m intraday108 rodar --maquina 1
```

**Máquina 2 · target de 1,5%**

```sh
python -m intraday108 rodar --maquina 2
```

**Máquina 3 · target de 2%**

```sh
python -m intraday108 rodar --maquina 3
```

O padrão usa até seis processos de treino e limita a uma thread o trabalho numérico dentro de cada processo. Ajuste com `--workers 4`, por exemplo. Os três comandos podem começar em qualquer ordem. Para testar a instalação em poucos minutos, acrescente `--piloto` a cada comando. O piloto usa seis pregões e quatro ativos e grava em `saida/piloto`. Ele verifica o encadeamento das etapas. A comparação com R$ 5.076,06 exige o histórico integral.

## Acompanhamento, retomada e consolidação

O terminal e `saida/completo/maquina-N/execucao-*.log` mostram a etapa, os blocos recuperados, os blocos terminados, o total de pregões por ativo e a estimativa de tempo restante do treino. A ETA usa o ritmo observado nesta execução e pode oscilar conforme a disponibilidade de histórico para cada ação. Durante a simulação, o log identifica a estratégia, a alocação e o progresso em pregões.

Cada bloco de treino concluído grava sinais, precisões e preços em `treino/`. Cada carteira concluída grava sua curva em `series/`. Se o processo parar, repita o comando no mesmo diretório de saída para continuar. O bloco ou a série interrompida recomeça. Para guardar rodadas em discos diferentes, use `--saida "/pasta/de/resultados"` nos comandos. Mudanças de código ou dados exigem uma nova pasta de saída.

Quando as três máquinas terminarem, reúna no mesmo computador as pastas `maquina-1`, `maquina-2` e `maquina-3` sob `intraday108/saida/completo/`. Basta transferir de cada máquina `series/`, `contrato.json` e `concluido.json`; o treino e os logs podem ficar no computador de origem. Execute na raiz do clone:

```sh
python -m intraday108 consolidar
```

O consolidador confere as combinações esperadas, o calendário comum, o código, a assinatura dos dados e o SVC de referência. Grava `series_108.csv` (data e 108 colunas de patrimônio) e `ranking_108.csv` (target, estratégia, alocação, capital, caixa e queda máxima percentual). A curva individual contém data, patrimônio, caixa e número de posições abertas. Para consolidar os três pilotos, use `python -m intraday108 consolidar --piloto`.

## Metodologia reproduzida

- **Universo e indicadores.** São 175 ativos com participação histórica na composição do Ibovespa. O calendário inclui até 260 observações anteriores a 2005 para aquecimento. A elegibilidade para a compra usa a composição do dia. Os indicadores são os 15 retornos e relações logarítmicas de preços `r1` a `r15`, incluindo `r13`. São calculados em linhas reais com OHLC consistente e volume positivo e realinhados ao calendário. Uma janela incompleta fica sem previsão.
- **Treino e target.** Para operar na abertura de D, a entrada usa indicadores até D−1. O par de treino mais recente liga indicadores de D−2 ao rótulo de D−1. O rótulo vale um quando a máxima do próprio pregão alcança abertura × (1 + target). Média e desvio para padronização vêm apenas da janela de treino. Um histórico de classe única produz uma previsão constante.
- **Modelos.** Cada família treina com 60, 75 e 90 pregões, refazendo o ajuste diariamente. O SVC usa kernel RBF, C = 1, gamma = 1/15 e tolerância 0,001, como na referência. Para estender o experimento, adotamos uma RNA com uma camada oculta de 10 unidades, ReLU, Adam e até 300 iterações, e uma Random Forest com 50 árvores e profundidade máxima 10. Ambas usam semente 42. Os hiperparâmetros e indicadores ficam fixos. As otimizações comparadas são as de carteira.
- **Ensembles.** Para cada ativo, dia e target, o total exige nove votos positivos. O parcial exige ao menos cinco votos positivos, com ao menos um de cada família. O ensemble por precisão usa o voto do modelo de maior precisão de classe positiva no respectivo treino. Em caso de empate, todos os líderes devem votar pela compra. Os ensembles exigem os nove componentes disponíveis.
- **Carteiras.** Cada uma das 12 estratégias gera três curvas independentes por target: pesos iguais, Markowitz de mínima variância long-only e máximo Sharpe long-only com taxa livre de risco de 2% ao ano. As otimizações usam somente fechamentos anteriores à entrada, até 76 preços para 75 retornos. Em caso de histórico insuficiente ou falha numérica, os otimizadores aplicam os fallbacks de pesos iguais do projeto.
- **Execução intraday.** Compra na abertura. Se a máxima atinge o target, a venda ocorre no preço-alvo. Caso contrário, a posição fica aberta até a primeira abertura disponível. As vendas pendentes na abertura liberam caixa antes das novas compras. Cada dia usa pesos sobre o caixa disponível nesse instante. Posições sem nova abertura permanecem marcadas pela última cotação disponível. O patrimônio inclui essas posições. Os valores são brutos, sem custos de transação, e o capital é contínuo ao longo dos 20 anos.

Os testes locais de regras de saída e voto podem ser executados com `python -m unittest intraday108.test_carteiras intraday108.test_treino`.
