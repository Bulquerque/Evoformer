"""Build updated 3.8 manuscript without changing earlier experimental claims.
Input summaries must be actual frozen panels; do not infer missing results."""
import argparse,shutil,subprocess
from pathlib import Path
import pandas as pd,numpy as np
p=argparse.ArgumentParser();p.add_argument('main',type=Path);p.add_argument('destination',type=Path);p.add_argument('--extended',type=Path);a=p.parse_args()
D=Path(__file__).resolve().parent.parent
src=D/'manuscrito';out=a.destination
out.mkdir(parents=True,exist_ok=True)
for f in src.iterdir():
 if f.is_file():shutil.copy2(f,out/f.name)
def get(d):
 t=pd.read_csv(d/'summary.csv');u=t[(t.scope.eq('full'))&(t.subset.eq('all'))]
 if u.empty:raise ValueError('No completed task block: do not integrate a provisional panel')
 z=u[u.budget.eq(180)].set_index('comparator')
 st=pd.read_csv(d/'status.csv')
 return u,z,st
def pct(x):return f'{100*(x-1):+.2f}%'.replace('.',',')
def dec(x):return f'{x:.3f}'.replace('.',',')
def dec1(x):return f'{x:.1f}'.replace('.',',')
def mil(x):return f'{int(x):,}'.replace(',','.')
u,z,s=get(a.main);assert len(s)==243 and s.status.eq('ok').all() and int(z.loc['original'].n_tasks)==9
x,y=z.loc['original'],z.loc['grade']
t=pd.read_csv(a.main/'trace_summary.csv').set_index('arm')
trans=pd.read_csv(a.main/'paired_budget_transitions.csv')
mat=trans[trans.arm.eq('adaptativa')]
shutil.copy2(a.main/'benchmark_long.png',out/'novas_bases_longas.png')
blocks=[]
blocks.append(f'''### 7.6 Replicação em nove bases reais e janelas de busca mais longas
Um painel adicional de seis bases (Schools, Housing, Hitters, College, Computers e Auto) com 54 trajetórias indicou redução de RMSE de 1,91% frente à política original e de 2,98% frente à grade na janela de dez segundos. O resultado motivou uma replicação de maior duração, acrescentando Ames, Airfare e Taxi. Não utilizamos os resultados do painel como preditores, nem alteramos a política em função das respostas de teste.
Foram planejadas três partições externas por base, três sementes em cada partição e três procedimentos: original, adaptativa e grade Ridge/HistGradientBoosting. Schools utiliza agrupamento por condado; Ames por bairro; Airfare por rota. Auto, Computers e Taxi têm partições temporais crescentes; as restantes utilizam três dobras. Taxi tem alvo binário (gorjeta registrada sim/não) codificado como 1/0; o erro quadrático não representa previsão de valor monetário nem assegura calibração.
As 243 trajetórias produziram 972 janelas elegíveis, em 10, 30, 90 e 180 segundos de CPU. Em cada uma, o último campeão interno concluído antes do corte é avaliado no teste externo. As janelas e sementes não são novas bases independentes. Combinamos a soma de erros quadráticos e as contagens dentro de tarefa e calculamos a média geométrica das razões de RMSE com peso igual para as nove tarefas.
A auditoria revelou que, embora o limite CPU solicitado fosse 180 segundos, a configuração de crescimento preservava uma guarda padrão de 90 segundos de relógio de parede nas duas buscas evolutivas. A grade não tinha essa mesma guarda. Portanto, o resultado não equivale a uma comparação que obrigue os três procedimentos a utilizar 180 segundos CPU.
: Figura 14. Erro relativo da adaptação em nove tarefas e quatro janelas de elegibilidade.
! novas_bases_longas
: Fonte: elaboração própria. As bandas correspondem aos extremos de omissão de uma tarefa, não a intervalos de confiança. Menor é melhor.''')
blocks.append(f'''### 7.7 O prazo maior não produziu vantagem sustentada
A adaptação apresentou diferença de {pct(u[(u.budget==10)&(u.comparator=='original')].geomean_ratio.iloc[0])} em relação à original aos dez segundos e {pct(x.geomean_ratio)} aos 180 segundos; frente à grade, o erro aos 180 segundos foi {pct(y.geomean_ratio)}. Venceu {int(x.wins)} de nove tarefas frente à original e {int(y.wins)} frente à grade. A omissão de uma tarefa por vez manteve a razão frente à original de {dec(x.min_loo)} a {dec(x.max_loo)} na janela longa.
A diferença entre os limites declarados e o tempo de atividade efetivo é importante. As medianas de CPU das buscas original e adaptativa foram {dec1(t.loc['original','cpu_median'])} e {dec1(t.loc['adaptativa','cpu_median'])} segundos, ante {dec1(t.loc['grade','cpu_median'])} na grade. Não houve nova troca de campeão em nenhuma das 81 células de cada braço evolutivo entre 90 e 180 segundos. Logo, a coincidência dos resultados nessas janelas não demonstra que o algoritmo deixou de se beneficiar de mais tempo disponível.
Na adaptação, 30 das 81 células apresentaram queda no erro externo de dez a 30 segundos e 32 tiveram aumento. De 30 a 90 segundos foram 19 quedas e 14 aumentos. A escolha de campeão é feita pelo objetivo interno, não por erro de teste; novas substituições podem favorecer o ajuste ao conjunto interno sem reduzir o erro externo (Cawley e Talbot, 2010).
Os recibos registraram {mil(t.loc['adaptativa','decisions'])} eventos de decisão adaptativa, {mil(t.loc['adaptativa','credit'])} com crédito e {mil(t.loc['adaptativa','gate'])} com filtro, admitindo sobreposição. São eventos sucessivos, não amostras independentes. A mediana do último campeão foi {dec1(t.loc['adaptativa','last_winner_median'])} segundos, contra {dec1(t.loc['original','last_winner_median'])} na original. Isso mostra que a política altera a dinâmica de busca, não que suas alterações causam melhora externa.
Todos os 243 recibos foram validados por hashes das partições, sementes, número de observações, janelas e finitude dos erros. A primeira execução foi interrompida pela conversão textual de Taxi; corrigimos a codificação antes de qualquer recibo Taxi, preservando os 27 recibos anteriores. O estudo não deve ser descrito como execução ininterrupta.''')
if a.extended:
 eu,ez,es=get(a.extended)
 ex,ey=ez.loc['original'],ez.loc['grade']
 nn=int(ex.n_tasks);valid=int(es.status.eq('ok').sum());expected=len(es)
 if valid!=expected or nn!=9:raise ValueError('Do not integrate incomplete extension into final manuscript')
 e=pd.read_csv(a.extended/'trace_summary.csv').set_index('arm')
 shutil.copy2(a.extended/'benchmark_long.png',out/'extensao_guarda.png')
 blocks.append(f'''### 7.8 Controle adicional da guarda de tempo
Para verificar a sensibilidade à guarda de relógio, realizamos uma segunda bateria que preserva os dados, as partições, os hiperparâmetros e a primeira semente de cada dobra. A única mudança nas duas buscas evolutivas é o aumento explícito da guarda de relógio de parede para 600 segundos, mantendo 180 segundos de CPU e os tetos de avaliações e rodadas. Reexecutamos a grade no mesmo protocolo. As 81 trajetórias do complemento não são agrupadas com as 243 anteriores.
Na janela de 180 segundos, a diferença de RMSE da adaptativa foi {pct(ex.geomean_ratio)} frente à original e {pct(ey.geomean_ratio)} frente à grade, com {int(ex.wins)} e {int(ey.wins)} vitórias nas nove bases. As medianas de tempo CPU foram {dec1(e.loc['original','cpu_median'])}, {dec1(e.loc['adaptativa','cpu_median'])} e {dec1(e.loc['grade','cpu_median'])} segundos, respectivamente. Os tetos de quantidade de avaliações permitem encerramento antes do teto CPU. A elegibilidade é medida pelo instante de conclusão do candidato; não implica uma garantia estrita de retorno dentro do orçamento.
: Figura 15. Comparação adicional com guarda de parede de 600 segundos e teto de CPU de 180 segundos.
! extensao_guarda
: Fonte: elaboração própria. Uma repetição de três dobras por tarefa. Não somar os dois painéis como replicações independentes.
A comparação evidencia a distinção entre tempo anunciado, trabalho realizado e qualidade obtida. A disponibilidade de mais tempo não assegura que a seleção do procedimento evolutivo supere as referências. Uma avaliação futura deve comparar uma política de interrupção baseada na estabilidade da validação com uma estratégia convencional sob a mesma regra de fim de busca.''')
original=(src/'artigo.txt').read_text()
old='A evidência indica forte sensibilidade à composição das tarefas e ao orçamento.'
new=f'Nas nove bases da replicação, o RMSE adaptativo aumentou {pct(x.geomean_ratio).lstrip(chr(43))} frente à original na janela longa. '+(f'Com a guarda de parede ampliada, aumentou {pct(ex.geomean_ratio).lstrip(chr(43))}. ' if a.extended else '')+'A evidência indica sensibilidade às tarefas e ao orçamento.'
assert old in original
original=original.replace(old,new,1)
old='Performance depended on the tasks included and the available CPU budget.'
new=f'In a nine-dataset replication, adaptive RMSE increased {100*(x.geomean_ratio-1):.2f}% against the original at the long eligibility window. '+(f'With a longer wall-clock guard, it increased {100*(ex.geomean_ratio-1):.2f}%. ' if a.extended else '')+'Performance depended on the tasks and budgets.'
original=original.replace(old,new,1)
old='A próxima comparação deve separar variação do tempo de execução e variação das partições, além de testar se a estabilidade da previsão em mais de uma divisão interna antecipa a utilidade de uma troca.'
new='A replicação adicional de nove bases com 243 trajetórias'+(' e o complemento de 81 com guarda de parede ampliada' if a.extended else '')+' também não sustentam a substituição da política original: os resultados dependem da janela e da tarefa. A próxima etapa deve testar se a estabilidade da previsão em mais de uma divisão interna antecipa a utilidade de uma troca, em vez de escolher a política pelo resultado de teste.'
assert old in original;original=original.replace(old,new)
original=original.replace('As nove bases novas têm de 142 a 944 observações','As nove bases da primeira ampliação têm de 142 a 944 observações')
original=original.replace('\n---\n## 8 Discussão','\n---\n'+'\n---\n'.join(blocks)+'\n---\n## 8 Discussão',1)
(out/'artigo.txt').write_text(original)
b=(src/'build.py').read_text()
# Preserve original style indices for later existing pages; new pages use dense style.
b=b.replace('for page, block in enumerate((ROOT/\'artigo.txt\').read_text(\'utf8\').split(\'\\n---\\n\'), 1):',f'for page, block in enumerate((ROOT/\'artigo.txt\').read_text(\'utf8\').split(\'\\n---\\n\'), 1):\n    legacy_page = page if page<=23 else (page-{len(blocks)} if page>{23+len(blocks)} else 22)')
b=b.replace('page in (19,23)','legacy_page in (19,23)').replace('page in (13,18)','legacy_page in (13,18)').replace('page==26','legacy_page==26').replace('dense = page in','dense = legacy_page in')
b=b.replace('width=Cm(13.5 if legacy_page','width=Cm(12.9 if text=="novas_bases_longas" else 14.0 if text=="extensao_guarda" else 13.5 if legacy_page')
(out/'build.py').write_text(b)
subprocess.run(['python',str(out/'build.py')],check=True)
print('Article source',out,'inserted',len(blocks),'pages')
