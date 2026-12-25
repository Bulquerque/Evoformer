# Evoformer | Quando vale a pena mudar a estrutura de um modelo?

A pergunta central é se o construtor consegue identificar uma modificação útil antes de gastar o orçamento avaliando alternativas. Para respondê-la, separamos a capacidade de representar uma boa composição da capacidade de encontrá-la. Os resultados abaixo sustentam um artigo exploratório sobre mecanismos e confiabilidade. A avaliação externa permanece em aberto.

![Contrastes por tarefa](comparisons.png)

## 1. O que os experimentos anteriores estabeleceram

| Etapa | Evidência registrada | Consequência |
|---|---|---|
| AGG 1.0 | Cache com previsões equivalentes em 40 pares e redução mediana de tempo de 14,4% | Medir ganho computacional separadamente de erro |
| 2.1 | Mutação local / original em RMSE de 1,018, intervalo descritivo de 0,985 a 1,051 | Isolar a escolha do local da escolha do operador |
| PaperLab | 17 políticas, XGBoost e 30 cenários, com seis famílias ou bases | A triagem reutilizou famílias conhecidas |
| Supreme 3.1 | No conjunto primário de 14 problemas, guiada / evolução sem orientação de 0,999 | A seleção de pais permaneceu ativa no controle |
| Manuscrito 0.3 | 420 ajustes de mecanismos e 72 de sensibilidade, além de 906 anteriores. Com 32 candidatos, contextual / controle de 1,0223 | Separar bandit, orientação da ação e escolha da base |
| 3.2 e 3.3 | Calibração por permutação e remoção do tempo na pontuação. Repetibilidade de grafos passou de 6/10 para 10/10 casos | Preferir pontuação reproduzível nas ablações |
| 3.4 | Seleção externa à busca entre grafo, RF e XGBoost | O seletor pode ganhar escolhendo uma árvore. É preciso medir quem venceu |

As linhas têm sobreposição. A numeração do manuscrito é independente da versão do motor. As fontes são os relatórios originais indexados no inventário do pacote mestre. Aqui recalculamos os dois contrastes da v3.4 abaixo, sem reexecutar os treinos históricos. Os demais resultados nesta tabela são registros históricos.

| Seleção híbrida / grafo | Tarefas | RMSE | CPU |
|---|---:|---:|---:|
| Validação do ciclo | 7 | 0,8892 | 2,2445 |
| Estresse posterior | 10 | 0,9934 | 2,2942 |

A vantagem observada caiu de 11,1% para 0,7%, com custo superior ao dobro em ambas as etapas. As linhas brutas ficam em results/v34. O arquivo all_comparisons.csv contém também comparações históricas auxiliares. O ZIP experimental preserva o restante.

## 2. A orientação podia ficar desligada

Duas situações diferentes se escondem sob o rótulo de busca guiada. A auditoria histórica 0.3 registrou probabilidade contextual zero em um preset antigo. A versão experimental 3.4 usou probabilidade 0,7, mas a calibração também limita esse caminho.

Se B é o número de permutações e k é a contagem de valores nulos pelo menos tão extremos quanto o observado, cada cauda é (1+k)/(B+1). Para três famílias, o ajuste é q = min(1, 3 min p). A intensidade é max(0, 1 − q/α). Para obter valor positivo é necessário B+1 > 3/α. Com α de 0,15 e B de 19, o menor q é 0,15. Mesmo o sinal mais forte recebe peso zero. Com B de 63, a intensidade máxima é 0,6875.

A configuração está em research/guard_study_v34.py no ZIP original e é importada por frozen_stress_v34.py. Isso restringe a interpretação da contribuição dos resíduos. A seleção de pais, o bandit e o seletor de modelos completos continuam operacionais. A configuração 3.3 examinada usa 63 permutações. O diagnóstico é uma heurística adaptativa, sem validade automática de teste confirmatório.

## 3. Piloto novo de busca

Cada condição combina cinco tarefas, três sementes e cinco métodos. O controle com 19 e o piloto com 63 somam 150 ajustes finais, com quatro métodos repetidos em cada par. Cada busca avalia 16 candidatos, com até oito nós e duas dobras internas. As tarefas sintéticas têm 440 linhas e oito variáveis. Diabetes usa 442 linhas, valores originais e três divisões da mesma base. Reservamos 30% para teste e usamos as mesmas partições em cada contraste. O piloto é exploratório e já foi examinado durante o desenvolvimento.

O estimador de comparação é a média geométrica das razões pareadas de RMSE, primeiro entre sementes, depois entre tarefas. Valores menores que 1 favorecem a coluna. A referência é a evolução com pais selecionados e mutações sem orientação. O bandit usa recompensas das mutações. O braço calibrado acrescenta diagnósticos, com 63 permutações. Ridge e ExtraTrees com 80 árvores são referências fixas. Os tempos não foram igualados.

| Tarefa | Bandit | Calibrada | Ridge | ExtraTrees |
|---|---:|---:|---:|---:|
| Diabetes | 0,996 | 0,996 | 0,974 | 1,027 |
| Friedman 1 | 0,963 | 1,017 | 1,087 | 0,882 |
| Linear | 0,994 | 0,994 | 0,993 | 1,268 |
| Ruído | 1,001 | 1,001 | 1,002 | 1,049 |
| Mudança de sinal por limiar | 1,449 | 1,338 | 1,397 | 0,868 |
| Conjunto | 1,067 | 1,061 | 1,080 | 1,009 |

Com 19 permutações, 0/60 diagnósticos tiveram peso positivo e os grafos finais coincidiram com o bandit em 15/15 casos. Com 63, foram 17/60 e 10/15. Houve 25 chamadas contextuais e 38 ofertas de informação residual em propostas avaliadas com sucesso. Uma rodada pode alimentar várias propostas. Em cada condição 28 dos 45 grafos finais tinham múltiplos nós. A mudança de comportamento não bastou para superar a evolução sem orientação. O impacto mais desfavorável veio da tarefa de limiar.

## 4. Piloto novo de composição

Mantivemos as partições e retiramos a busca para avaliar seis grafos fixos. São 90 ajustes finais. A regressão Ridge estima a tendência. A árvore tem profundidade máxima cinco e cinco exemplos mínimos por folha. Os grafos paralelos combinam a regressão e a árvore por Ridge sobre previsões fora da dobra. A forma aumentada também entrega a tendência à árvore. Na estrutura residual compartilhada, a árvore recebe essa entrada, aprende o erro da tendência e devolve a previsão corrigida. O combinador recebe a tendência e a previsão corrigida.

| Tarefa | Ridge | Árvore | Correção sem stack | Aumentada | Residual compartilhada |
|---|---:|---:|---:|---:|---:|
| Diabetes | 0,991 | 1,176 | 1,096 | 0,991 | 0,997 |
| Friedman 1 | 1,069 | 1,323 | 0,906 | 1,018 | 0,874 |
| Linear | 0,996 | 2,136 | 1,118 | 1,000 | 1,004 |
| Ruído | 1,022 | 1,127 | 1,174 | 0,998 | 1,001 |
| Limiar | 1,100 | 0,937 | 0,887 | 0,865 | 1,015 |
| Razão contra paralelo | 1,035 | 1,285 | 1,029 | 0,973 | 0,977 |

A forma residual compartilhada venceu a paralela em duas das cinco tarefas. Retirando Friedman 1, a razão passa de 0,9766 a 1,0042. Essa sensibilidade é pós-hoc. Em limiar, transmitir a previsão como atributo foi mais útil que corrigir o resíduo. A comparação entre aumentada e compartilhada muda o alvo e a reconstrução da saída, preservando as arestas. O custo de reajuste varia entre arquiteturas.

## 5. Próxima contribuição proposta

Antes de adicionar novos operadores, medir se o erro restante pode ser corrigido em dados separados. Para uma previsão atual f, uma modificação g e uma observação com resíduo r = y − f, defina d = g − f. A redução exata do erro quadrático é 2rd − d². Uma ramificação grande pode piorar o erro mesmo apontando na direção correta. O primeiro termo mede alinhamento e o segundo cobra amplitude.

Estimar o ganho por dobra em dados internos independentes do ajuste de f e g. Comparar a mediana dos ganhos menos uma penalidade pela dispersão com o custo incremental de ajuste e inferência. Quando a evidência for fraca, manter exploração sem orientação. Registrar o que a política teria escolhido sem esse sinal e validar o ganho em tarefas novas. Essa é uma hipótese para o protocolo seguinte. A identidade algébrica, isoladamente, não constitui novidade científica.
