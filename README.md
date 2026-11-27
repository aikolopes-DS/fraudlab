# FraudLab

Detecção de fraude em cartão: experimentos reproduzíveis, participação real no Kaggle e uma apresentação em português que liga a matemática ao cotidiano.

[Baixar a AED v0.4](https://github.com/aikolopes-DS/fraudlab/releases/download/v0.4.0/AED-FraudLab-entrega.zip) · [Estudo de caso e player](https://aikolopes-fraudlab.aikol9pes.chatgpt.site) · [Slides](https://aikolopes-fraudlab.aikol9pes.chatgpt.site/presentation/slides.html) · [Release e hashes](https://github.com/aikolopes-DS/fraudlab/releases/tag/v0.4.0)

Extraia o ZIP e abra `ENTREGA.html`: vídeo, slides, legendas, código, instruções e comprovantes ficam juntos. A v0.4 foi publicada, baixada anonimamente e testada com os arquivos extraídos em desktop e celular. O README incluído no ZIP registra a fonte congelada anterior à publicação; os recibos posteriores estão neste repositório. O envio para disputar a competição é feito no Kaggle: a submissão `58490653` foi processada, com score público 0,95183.

[![Checks](https://github.com/aikolopes-DS/fraudlab/actions/workflows/check.yml/badge.svg)](https://github.com/aikolopes-DS/fraudlab/actions/workflows/check.yml)

O objetivo é disputar as primeiras posições no [Playground S6E11](https://www.kaggle.com/competitions/playground-series-s6e11). O prazo publicado é 30/11/2026 às 23h59 UTC. A métrica é ROC-AUC. A posição pública durante a competição é provisória; vencer depende dos resultados, não de uma promessa.

## Apresentar ao vivo

No ZIP, abra `ENTREGA.html` e selecione **Slides**. Os links abaixo abrem o mesmo material, no modo de rolagem, no início de cada bloco.

- Problema, proposta e definição do que o modelo prevê, slides 1 a 5. [Abrir o primeiro slide](https://aikolopes-fraudlab.aikol9pes.chatgpt.site/presentation/slides#slide-1)
- Dados, atributos e divisão para validar o modelo, slides 6 a 11. [Abrir o slide 6](https://aikolopes-fraudlab.aikol9pes.chatgpt.site/presentation/slides#slide-6)
- Média das probabilidades das 16 redes RealMLP e exemplo cotidiano, slides 98 e 99. [Abrir o slide 98](https://aikolopes-fraudlab.aikol9pes.chatgpt.site/presentation/slides#slide-98)
- Trecho de código da RealMLP e sua explicação simples, slides 183 e 184. [Abrir o slide 183](https://aikolopes-fraudlab.aikol9pes.chatgpt.site/presentation/slides#slide-183)
- Resultado na competição e limites da avaliação, slides 186 e 187. [Abrir o slide 186](https://aikolopes-fraudlab.aikol9pes.chatgpt.site/presentation/slides#slide-186)

## Estado do projeto

Este é o único acompanhamento de tarefas. A rechecagem de 27/11/2026 confirmou os materiais públicos e a melhor submissão, **R23**, com AUC pública **0,95183**. A posição provisória era **1.024/3.359** às 15h26, em São Paulo. O vídeo e o site exibem a posição **626/2.135** observada em 17/11 às 23h12. A classificação privada depende do encerramento em 30/11 às 20h59, horário de São Paulo. [Rechecagem de 27/11](evidence/recheck-2026-11-27.json)

| Pedido | Resultado esperado | Estado real | Evidência |
| --- | --- | --- | --- |
| Competição vigente e inscrição | Regras verificadas, acesso aos dados e conta inscrita | Conferido; arquivos oficiais baixados pela conta `aikoog` | [Regras verificadas](docs/competition.md) |
| Programar para competir | Rede neural treinada, comparação e melhoria com validação correta | R22: híbrida OOF 0,95170749, melhor que R18 em 4/5 folds. R23: RealMLP própria com 16 membros, três épocas nos 699.960 rótulos, dois modelos próprios reutilizados e GPT-2 público creditado. Em 27/11, os três checkpoints próprios previram novamente as 299.984 transações oficiais de teste. A mistura reproduzida em CPU teve erro absoluto máximo de 2,89×10⁻⁸ diante do CSV submetido. A combinação R24 atingiu OOF 0,95170627, melhorou 1/5 folds e ficou fora da submissão. A OOF é de CV exploratória. | [R22](evidence/round22-results.json), [R23](evidence/round23-results.json), [rechecagem e comparação R24](evidence/recheck-2026-11-27.json) |
| Concorrer de verdade | Submissão processada, score e posição com data | Melhor envio `58490653`, AUC pública 0,95183. Os 12 envios foram processados e o download oficial do melhor CSV tem SHA idêntico ao local. A seleção automática prevista nas regras segue aplicável. Primeiras posições ainda não alcançadas. | [Consulta oficial e arquivo conferido](evidence/recheck-2026-11-27.json), [snapshot do vídeo](evidence/round23-public.json) |
| Apresentar com profundidade | Slides narrados PT-BR, matemática seguida de analogia, código e ranking | v0.4 publicada: 87min58s, 198 slides, 78 pares e 62 fórmulas; 13 trechos de código literal. Decodificação AV integral, ASR integral e 1.181 legendas conferidas; todos os quadros examinados em contatos, com abertura individual dos densos. Roteiro completo auditado contra fontes, métricas e bibliotecas. Isso não declara escuta humana ou reprodução contínua integral; ASR erra nomes e números. Fórmulas HTML longas exigem paisagem/zoom no celular | [Vídeo e arquivos](https://github.com/aikolopes-DS/fraudlab/releases/tag/v0.4.0), [cobertura e timestamps](evidence/aed-content.json), [prova audiovisual](evidence/media.json) |
| Hospedar e usar no portfólio | Repositório público e landing profissional com fotos reais, vídeo e download | Landing conferida em desktop e celular. Os quatro assets da release foram baixados anonimamente e os 471 arquivos do ZIP foram conferidos. Notebook V8 publicado com dependências offline fixadas. Uma cópia privada de fonte idêntica executou a CV R18 e os refits R20 no Kaggle, com os dois CSVs baixados e validados. O apêndice R23 exporta as fontes. | [Site](https://aikolopes-fraudlab.aikol9pes.chatgpt.site), [notebook V8](https://www.kaggle.com/code/aikoog/fraudlab-reproducible-neural-fraud-detection), [evidências de execução e publicação](evidence/recheck-2026-11-27.json) |
| Testar e revisar | Contratos testados, revisão independente e verificação publicada | 370 testes e 81 subtestes passaram na revisão de compatibilidade do notebook. O pacote v0.4 tem sua própria prova da fonte congelada 17d43d7, com 369 testes e 81 subtestes. As revisões de checkpoints, fórmulas, roteiro e quadros estão registradas. | [CI da revisão do notebook](https://github.com/aikolopes-DS/fraudlab/actions/runs/46045043817), [CI do pacote](https://github.com/aikolopes-DS/fraudlab/actions/runs/44226439599), [conteúdo](evidence/aed-content.json) |

## Princípios

- Poucas peças, responsabilidades claras e dependências justificadas.
- Dados, credenciais e checkpoints não entram no Git. Código público sob MIT; a licença dos dados é independente.
- Pré-processamento ajustado apenas no treino de cada divisão. IDs não viram preditores por padrão.
- Arquivo submetido e experimento ligados por hashes, configuração e registro de métricas.
- Sem inventar resultados: validação local, teste simulado, score público e classificação final têm estados próprios.
- Nenhuma duração fixa para o vídeo. Todo conceito complexo recebe uma explicação simples com exemplo cotidiano no slide imediatamente seguinte.

## Estrutura

```text
src/fraudlab/       inspeção, treinamento, avaliação e submissão
tests/             contratos dos dados e da validação
presentation/      slides, roteiro, narração e exportação
site/              estudo de caso estático
evidence/          fatos públicos verificados, sem dados brutos
docs/              requisitos, arquitetura e operação
data/raw/          CSVs do Kaggle, ignorados pelo Git
artifacts/         experimentos e mídia gerada, ignorados pelo Git
```

Os comandos de instalação, treino, submissão, apresentação e site estão em [Executar o projeto](docs/reproduce.md). Requisitos e decisões estão em [Arquitetura](docs/design.md).
