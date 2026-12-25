import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import matplotlib
matplotlib.use('Agg')
from matplotlib.figure import Figure
from matplotlib.text import Text
translations={
'Grade de 16':'16-model grid','Paralela':'Parallel','Aumentada':'Augmented','Compartilhada':'Shared','Reinício':'Restart','Evolução':'Evolution','Calibrada':'Calibrated','Residual direta':'Direct residual','Árvore':'Tree','Média':'Mean',
'Compart.':'Shared','paralela':'parallel','reinício':'restart','bandit':'bandit','placebo':'placebo','grade':'grid',
'Variação do RMSE da adaptativa frente à original (%)':'Adaptive vs. original RMSE change (%)',
'Variação do RMSE (%)':'RMSE change (%)','CPU disponível (s)':'Available CPU (s)',
'Ampliação sem a conjunta':'Detail excluding combined','Quatro alternativas':'Four alternatives',
'Participação nas alterações avaliadas (%)':'Share of evaluated edits (%)',
'Crédito':'Credit','Filtro':'Gate','Conjunta':'Combined','Adaptativa':'Adaptive','Original':'Original','Grade':'Grid',
'Bases empíricas':'Empirical datasets','Simulações':'Simulations','Alterações (%)':'Edits (%)',
'Crédito positivo':'Positive credit','Substituição do líder':'Incumbent replacement',
'CPU por ajuste externo (ms)':'CPU per outer fit (ms)','RMSE relativo à Ridge':'RMSE relative to Ridge',
'Candidatos':'Candidates','Nós no grafo selecionado':'Nodes in selected graph','Número de ajustes':'Number of fits','Ativações em 20 diagnósticos':'Activations in 20 diagnostics',
'Entrada':'Input','Padronização':'Standardization','Média':'Mean','Candidato':'Candidate','Mínimo acumulado':'Running minimum','Objetivo interno':'Internal objective','Ordem de avaliação':'Evaluation order',
'Piloto':'Pilot','Extensão':'Extension','Blocos':'Blocks','Diabetes':'Diabetes','Friedman 1':'Friedman 1','Linear':'Linear','Ruído':'Noise','Limiar':'Threshold','Engel':'Engel','Fair':'Fair','RAND HIE':'RAND HIE','Curva':'Curve','Interacao':'Interaction','Hibrida':'Hybrid','Cattaneo':'Cattaneo',
'Principal':'Primary','Repetição':'Repeat','Crédito':'Credit','Filtro':'Gate',
'RMSE relativo':'Relative RMSE'
}
import re
original=Figure.savefig
def translate(s):
 if s in translations:return translations[s]
 for a,b in sorted(translations.items(),key=lambda x:-len(x[0])):
  if a in s:s=s.replace(a,b)
 return s
def save(self,*a,**kw):
 for t in self.findobj(match=Text):
  t.set_text(translate(t.get_text()))
 return original(self,*a,**kw)
Figure.savefig=save
import runpy
for m in ['validation.plots','validation.example','scale.figures','adaptive.figures']:
 runpy.run_module(m,run_name='__main__')
