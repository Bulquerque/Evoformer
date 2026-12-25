# Arquitetura e migração

## O programa e seu construtor

Evoformer é o nome único desta distribuição. A linhagem recuperada usa EvoBias. Não foi localizada uma segunda implementação autônoma com o nome novo. A distinção útil é entre programa, treino e busca. São responsabilidades, sem exigir três motores independentes.

1. O grafo de inferência tem nós tipados em ordem topológica. Um ramo pode consumir as entradas originais, saídas dos pais ou ambas. Uma mesma previsão pode alimentar vários ramos. O compilador estima o trabalho adicional de treinamento. A largura e a profundidade emergem das dependências.
2. O plano de treino trata previsões dos pais como dados supervisionados. Para treinar um filho, o motor produz previsões fora da dobra por reajuste dos ancestrais. Na inferência usa os pais reajustados. O custo cresce com o aninhamento. Um DAG de cinco nós pode exigir muito mais de cinco ajustes.
3. A busca mantém candidatos, escolhe pais, propõe edições válidas e avalia o ganho. O arquivo preserva diversidade de previsões. O bandit distribui tentativas entre operadores com base em recompensas. Os diagnósticos de resíduos podem alterar a operação ou oferecer informação à escolha da base. O treino de cada estimador segue seu próprio algoritmo.

## Onde ler o código

| Questão | Módulos em evoformer/ | Teste em tests/ |
|---|---|---|
| Tipos, compartilhamento, serialização e OOF | graph.py, compiler.py | test_graph_pareto.py |
| Crescimento, substituição e recombinação | growth.py, morphogenesis.py | test_morphogenesis_v2.py |
| Em que nó intervir | local_growth.py, marginal_diagnostics.py, site_credit.py | test_site_credit_v23.py |
| Controle de custo e reuso | hard_budget.py, provenance_cache.py | test_hard_budget_stability_v24.py |
| Calibração por permutação | calibrated_guidance.py, presets.py | test_study.py |
| Seleção de modelos completos | anchored_selection.py | test_anchor_gate_v34.py |
| Contrastes e validação dos dados | composition.py, study.py, audit_study.py | test_artifacts.py |

A rede amórfica é uma família de grafos acíclicos, com operadores de base, transformação, média, stacking, atenção, resíduo, mistura, bagging e boosting. Um nó residual aprende o erro do pai e adiciona sua previsão à dele. Um nó stack ajusta Ridge às previsões fora da dobra. A implementação de TransferPrior classifica candidatos com exemplos anteriores e requer separação manual de tarefas. Sua presença não demonstra transferência bem-sucedida.

## Um grafo realmente escolhido

Em results/pilot/graphs.jsonl, procure friedman, semente 11, calibrated. Uma regressão Ridge alimenta uma ExtraTree juntamente com X. O primeiro stack combina as duas previsões. Outra ExtraTree recebe X em paralelo. O stack final reúne o primeiro stack e a árvore independente. Esse exemplo demonstra ramificação e reuso. O desempenho médio da política é uma pergunta separada.

## Mudanças em 3.5.0.dev1

- O pacote e as classes públicas adotam evoformer e EvoformerModel. O número da versão foi sincronizado com pyproject.toml. O código anterior reportava 3.3.0 internamente no pacote 3.4.
- Uma divisão pela mediana pode deixar um lado vazio, inclusive em colunas binárias. O contraste passa a valer zero também nas permutações. Antes, uma divisão indefinida podia contaminar o máximo e distorcer a cauda estimada.
- A cada tentativa descartada, a busca limpa o alvo e os indicadores da proposta. Os eventos bem-sucedidos mostram proposal_attempts, contextual_route e residual_hint. O último indica que um diagnóstico foi oferecido ao mutador. A exploração interna pode ignorá-lo. Os indicadores podem coincidir.
- Aviso automático para resolução insuficiente da calibração. As configurações antigas ainda podem ser reproduzidas. Os novos módulos adicionam comparações pareadas e auditoria.
- O controle de tempo continua cooperativo na busca padrão. Use o executor isolado para tetos rígidos, com testes específicos da plataforma.

## Migração

O namespace e os identificadores serializados mudaram. Preserve o ambiente original para ler objetos antigos confiáveis. Recrie a especificação no novo namespace e valide as previsões em dados controlados antes de migrar. Evite carregar objetos pickle de procedência desconhecida. O arquivo histórico conserva as versões originais e os contratos antigos. As identificações históricas em LICENSE, tabelas e referências preservam a proveniência.
