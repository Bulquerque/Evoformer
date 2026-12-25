# Evidências

Os arquivos pilot e control19 trazem o desenho, as métricas, os grafos e os eventos por busca. Cada linha de scores.csv representa o ajuste final de um método para a combinação de tarefa e semente. O campo graph fica vazio para os dois modelos fixos. cpu_s mede CPU do ajuste, busca e previsão, fora da geração de dados. Os tempos internos do motor cobrem fases menores. O arquivo composition.csv usa a mesma convenção. O rótulo null é literal. Use keep_default_na=False com pandas.

audit.txt registra verificações locais. Os dois JSON na raiz e os CSV em v34 são históricos. A rotina de auditoria verifica as duas comparações históricas selecionadas. Os demais dados históricos permanecem nos ZIPs de origem. Na versão dev2, a suíte pública com os backends opcionais registrou 307 aprovações e uma omissão ligada aos preços privados. Com os preços disponíveis em ambiente separado, os 308 testes passaram. Os avisos estão em pytest.txt. O fluxo de integração contínua ainda não foi executado em servidor externo.

Repetição local com o wheel instalado em diretório separado, no mesmo ambiente de dependências: os 75 resultados de pilot e os 90 de composition coincidiram exatamente nas colunas comparadas, excluindo cpu_s. Não houve repetição integral das baterias antigas.

Registro de desenvolvimento: um primeiro piloto com B=19 revelou divisões inválidas em partições vazias. O controle armazenado já contém a correção. Uma primeira comparação de composição usou identificadores de nó diferentes. O desenho final manteve o mesmo identificador de árvore entre variantes e acrescentou augmented para separar o efeito da entrada extra. Essas decisões foram exploratórias.

A repetição dev2 abrangeu as 285 avaliações. O arquivo replay.txt resume a execução do pacote instalado. A comparação exige identificadores de grafos iguais e RMSE dentro de tolerância relativa de 1e-10 e absoluta de 1e-12.
