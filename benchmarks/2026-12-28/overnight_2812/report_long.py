"""Assemble a concise, evidence-driven Portuguese benchmark report after closure.
Pass only frozen summary files, never select or modify models."""
from pathlib import Path
import argparse,pandas as pd,numpy as np
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from xml.sax.saxutils import escape
p=argparse.ArgumentParser();p.add_argument("main",type=Path);p.add_argument("output",type=Path);p.add_argument("--extended",type=Path);args=p.parse_args()
style=getSampleStyleSheet();style.add(ParagraphStyle(name="Pt",fontName="Helvetica",fontSize=10.4,leading=14,spaceAfter=8,textColor=colors.HexColor("#1e252b")));style.add(ParagraphStyle(name="CaptionPt",fontSize=8.5,leading=11,textColor=colors.HexColor("#45545d"),spaceAfter=8))
st=[]
def P(x):st.append(Paragraph(x,style["Pt"]))
def H(x):st.append(Paragraph(x,style["Heading2"]))
def table(rows,widths=None):
 t=Table(rows,colWidths=widths,repeatRows=1,hAlign="LEFT");t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#243b42")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTNAME",(0,1),(-1,-1),"Helvetica"),("FONTSIZE",(0,0),(-1,-1),9),("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#f1f4f4"),colors.white]),("LINEBELOW",(0,-1),(-1,-1),.5,colors.HexColor("#466069"))]));st.append(t);st.append(Spacer(1,8))
def pct(x):return f"{100*(x-1):+.2f}%".replace(".",",")
def f3(x):return f"{x:.3f}".replace(".",",")
def panel(d,label,expected,rep):
 s=pd.read_csv(d/"status.csv");n=int((s.status=="ok").sum());missing=int((s.status=="missing").sum());bad=len(s)-n-missing
 w=pd.read_csv(d/"windows.csv");paired=pd.read_csv(d/"paired_windows.csv")
 summ=pd.read_csv(d/"summary.csv")
 full=summ[summ.scope.eq("full")]
 scope="full" if not full.empty else "provisional"
 z=summ[(summ.scope.eq(scope))&(summ.subset.eq("all"))]
 H(label)
 P(f"{n}/{expected} trajetórias válidas; {len(w)} janelas elegíveis, {len(paired)} janelas em células com os três braços. {missing} ausentes, {bad} inválidas ou erros. {rep}. A contagem de janelas não é o número de experimentos independentes.")
 if z.empty:P("Não há painel completo de tarefas para a comparação agregada.");return
 P("A razão é a média geométrica de RMSE adaptativa/comparador, com peso igual por tarefa; menor que 1 favorece a adaptativa. As sementes repetem as mesmas partições. "+("Painel de tarefas completamente medido por janela." if scope=="full" else "Resultado provisório: inclui tarefas com ao menos uma repetição completa das três dobras."))
 rows=[["CPU (janela)","Tarefas","vs original","vs grade","Vitórias O/G"]]
 for t,g in z.groupby("budget"):
  b=g.set_index("comparator")
  if not {"original","grade"}<=set(b.index):continue
  u,v=b.loc["original"],b.loc["grade"]
  rows.append([f"{t:.0f} s",str(int(u.n_tasks)),pct(u.geomean_ratio),pct(v.geomean_ratio),f"{int(u.wins)}/{int(v.wins)}"])
 table(rows,[32*mm,24*mm,31*mm,31*mm,29*mm])
 p180=z[z.budget.eq(180)].set_index("comparator")
 if len(p180)==2:
  x=p180.loc["original"];y=p180.loc["grade"]
  P(f"Na janela 180 s: adaptativa vs original {pct(x.geomean_ratio)}; vs grade {pct(y.geomean_ratio)}. Vitórias em {int(x.wins)}/{int(x.n_tasks)} e {int(y.wins)}/{int(y.n_tasks)} tarefas. Os intervalos de exclusão de uma tarefa contra original vão de {f3(x.min_loo)} a {f3(x.max_loo)} (não são ICs).")
 pic=d/"benchmark_long.png"
 if pic.exists():
  st.append(Image(str(pic),width=167*mm,height=69.8*mm))
  st.append(Paragraph("Figura: diferenças de erro; banda é a faixa de exclusão de uma tarefa. Não constitui intervalo inferencial.",style["CaptionPt"]))
 diag=d/"trace_summary.csv"
 if diag.exists():
  q=pd.read_csv(diag)
  rows=[["Braço","CPU mediana","Candidatos med.","Campeões med.","Último campeão(s)"]]
  for x in q.itertuples():rows.append([x.arm,f"{x.cpu_median:.1f}",f"{x.candidate_median:.0f}",f"{x.winner_updates_median:.0f}",f"{x.last_winner_median:.1f}"])
  table(rows,[27*mm,29*mm,34*mm,34*mm,42*mm])
  if "adaptativa" in set(q.arm):
   x=q[q.arm.eq("adaptativa")].iloc[0]
   P(f"Na política adaptativa registraram-se {int(x.decisions):,} decisões, {int(x.credit):,} com crédito e {int(x.gate):,} com gate (contagens podem se sobrepor). São eventos de busca, não observações independentes.")
st.append(Paragraph("Evoformer 3.8.0",style["Title"]))
st.append(Paragraph("Benchmark ampliado, orçamento de busca e comparação externa",style["Heading2"]))
P("28 de dezembro de 2026 | relatório de pesquisa e replicação, não revisão por pares.")
H("Pergunta experimental")
P("O controlador adaptativo escolhe quando usar crédito marginal e filtro pareado durante a evolução de DAGs. Comparamos adaptação, a política original e uma grade Ridge/HistGradientBoosting. O alvo é erro externo em dados reais, sem ajuste do método com respostas do teste. A grade usa um protocolo interno distinto; não isolamos causalmente uma só mecânica pelo contraste entre braços.")
P("Nove bases: Schools, Housing, Hitters, College, Computers, Auto, Ames, Airfare e Taxi. As três últimas ampliam a rodada externa anterior. Ames usa grupos por bairro; Airfare por rota; Taxi usa expansão temporal e desfecho binário (gorjeta sim/não, 0/1), não valor monetário. Os demais seguem as partições arquivadas. A avaliação Taxi não é uma garantia de calibração de probabilidades.")
H("Orçamento e integridade")
P("O protocolo principal solicita 180 s CPU, mas GrowthConfig mantinha a guarda padrão de 90 s de relógio de parede. A grade não tinha essa mesma guarda. Logo, 90 e 180 s são janelas de elegibilidade, não promessa de aproveitar todo o orçamento. Cada modelo contado foi concluído antes da janela; a execução total pode ultrapassar o teto cooperativo. O complemento, quando medido, eleva explicitamente a guarda de parede a 600 s mantendo teto CPU 180 e demais parâmetros. Os protocolos não são combinados.")
P("A primeira execução foi interrompida pela conversão do desfecho textual Taxi. Antes de qualquer recibo Taxi, corrigimos sim/não para 1/0 e conferimos as 27 partições. Os 27 recibos anteriores permaneceram byte-idênticos. O painel final não deve ser descrito como execução ininterrupta.")
st.append(PageBreak())
panel(args.main,"Painel principal: guarda padrão de parede",243,"3 repetições planejadas por partição")
if args.extended:
 st.append(PageBreak())
 panel(args.extended,"Complemento: guarda de parede ampliada",81,"1 repetição planejada por partição")
st.append(PageBreak())
H("Interpretação e decisão científica")
P("O painel anterior de seis bases com janela 10 s encontrou razão adaptativa/original 0,981 e adaptativa/grade 0,970, mas com ganho variável por tarefa e regressão em 3 s. A avaliação atual deve ser julgada pelos resultados acima, não por esse resultado selecionado. O desempenho do controlador não é automaticamente superior em orçamentos maiores.")
P("Aumentar o orçamento não garante redução do erro externo: o objetivo interno é usado em buscas sucessivas, e a seleção pode favorecer candidatos que generalizam pior. A quantidade de vencedores internos, o último instante de troca e as transições de janelas estão nos recibos. O experimento não demonstra que o mecanismo adaptativo causa ganho nem que uma única política domina todos os tipos de tarefa.")
P("Não se devem contar dobras, sementes ou janelas da mesma trajetória como tarefas independentes. A agregação combina SSE e número de observações dentro de tarefa e janela antes de calcular a razão, dando peso igual às tarefas. Os painéis de nove bases e de oito alvos estritamente regressivos estão separados nas tabelas de sensibilidade; não se presume distribuição representativa de todos os problemas.")
H("Reprodução")
P("Use a origem 3.8.0 preservada no suplemento; Python, pandas, NumPy, scikit-learn, threadpoolctl e rdatasets 0.2.10. Os scripts run.py, base.py no complemento, aggregate.py, diagnostics.py, figures_long.py e os protocolos congelados tornam auditável a avaliação. As saídas raw em JSON/GZIP registram sementes, hashes de partições, modelos elegíveis, erros e sequência de escolhas. A guarda por tempo real pode alterar a quantidade de propostas em outro hardware.")
P("Fontes dos dados: <link href='https://vincentarelbundock.github.io/Rdatasets/'>Rdatasets, catálogo e documentação originais</link>. Métodos e bibliografia do Evoformer estão no manuscrito principal arquivado. Nenhum novo dado externo foi alterado após a avaliação.")
def footer(c,doc):
 c.setFont("Helvetica",8);c.setFillColor(colors.HexColor("#566569"));c.drawString(20*mm,13*mm,"Evoformer | Benchmark 28/12/2026");c.drawRightString(190*mm,13*mm,str(doc.page))
SimpleDocTemplate(str(args.output),pagesize=A4,rightMargin=20*mm,leftMargin=20*mm,topMargin=17*mm,bottomMargin=20*mm).build(st,onFirstPage=footer,onLaterPages=footer)
