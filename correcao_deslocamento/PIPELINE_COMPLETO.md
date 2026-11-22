# Pipeline original completo com saídas isoladas

O executor `run_pipeline_original_completo.py` chama os módulos originais do projeto. Ele não reimplementa treino, ensembles, operações ou otimizações.

O isolamento funciona mudando o diretório de trabalho para:

```text
data/experimentos/correcao_deslocamento_completo/
```

Como os módulos originais escrevem em `./data/...`, os resultados novos ficam em:

```text
data/experimentos/correcao_deslocamento_completo/data/train/
data/experimentos/correcao_deslocamento_completo/data/ensemble/
data/experimentos/correcao_deslocamento_completo/data/tecnicas/
data/experimentos/correcao_deslocamento_completo/visualization/
```

As pastas históricas `data/train`, `data/ensemble` e `data/tecnicas` não são lidas nem alteradas. Somente `data/pre_process` é compartilhada por um link simbólico, como entrada. O cache antigo de hiperparâmetros é **copiado** para a execução nova; não é ligado ao original.

## Preparar e conferir as pastas

```bash
.venv/bin/python correcao_deslocamento/run_pipeline_original_completo.py --etapa preparar
```

## Teste pequeno

```bash
.venv/bin/python correcao_deslocamento/run_pipeline_original_completo.py \
  --etapa treino --ativos PETR4 VALE3
```

Um treino parcial não recebe marcador de conclusão e não libera automaticamente as etapas seguintes.

## Execução completa

É recomendável executar uma etapa de cada vez:

```bash
.venv/bin/python correcao_deslocamento/run_pipeline_original_completo.py --etapa treino
.venv/bin/python correcao_deslocamento/run_pipeline_original_completo.py --etapa ensemble
.venv/bin/python correcao_deslocamento/run_pipeline_original_completo.py --etapa tecnicas
.venv/bin/python correcao_deslocamento/run_pipeline_original_completo.py --etapa plots
```

Ou todas em sequência:

```bash
.venv/bin/python correcao_deslocamento/run_pipeline_original_completo.py --etapa tudo
```

O treino pula combinações completas já existentes. Se a execução for interrompida, rode o mesmo comando novamente. Cada execução também grava um log em `logs/`.

## Conteúdo do experimento

- RNA, Random Forest e SVC;
- janelas 60, 75 e 90;
- alvos 1%, 1,5% e 2%;
- ensembles total, parcial e por precisão;
- estratégia 1/n;
- Markowitz máximo Sharpe e mínima variância;
- estratégias aleatórias de comparação;
- capitais individuais de cada combinação técnica + janela;
- gráficos finais de ensembles e técnicas.

O executor confere antes do treino que `DESLOCAMENTO_TESTE == 4`.

## Espaço em disco

Os resultados históricos ocupam aproximadamente 27 GB. O executor exige, por segurança, 32 GiB livres antes de iniciar uma etapa longa. No momento da preparação havia cerca de 21 GiB livres no volume atual, portanto é necessário liberar espaço ou escolher outro disco.

Exemplo usando um volume externo:

```bash
.venv/bin/python correcao_deslocamento/run_pipeline_original_completo.py \
  --raiz /Volumes/MeuDisco/correcao_deslocamento_completo \
  --etapa treino
```

Existe a opção `--ignorar-aviso-espaco`, mas ela não é recomendada.

## Execução longa no macOS

Depois de resolver o espaço, o treino pode ser iniciado sem impedir o repouso da máquina:

```bash
nohup caffeinate -dimsu \
  .venv/bin/python correcao_deslocamento/run_pipeline_original_completo.py --etapa treino \
  > data/experimentos/correcao_deslocamento_completo/launcher_treino.log 2>&1 &
```

O executor também mantém logs próprios dentro da pasta `logs`. Se o processo for interrompido, execute a mesma etapa novamente; combinações completas são puladas.
