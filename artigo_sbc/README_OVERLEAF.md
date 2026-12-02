# Como compilar o artigo no formato oficial da SBC (Overleaf / LaTeX)

Este diretório contém o artigo completo em LaTeX no padrão da Sociedade Brasileira de Computação (SBC):

- `main.tex` — manuscrito principal (Resumo, Abstract, 5 seções obrigatórias, tabelas, gráficos em `pgfplots` e figuras).
- `referencias.bib` — base bibliográfica BibTeX (`\bibliographystyle{sbc}`).
- `figuras/` — as 5 figuras geradas pelo pipeline em `outputs/figures/`.

## Passo a passo correto no Overleaf (evitando o erro do projeto em branco)

Se o Overleaf gerou um PDF só com o nome do projeto (`TP - Midias`, `December 2026`, `1 Introduction`), significa que ele ainda está compilando o arquivo padrão em branco do projeto (ou faltam `sbc-template.sty` e `sbc.bst`). Para corrigir:

1. **Abra o template oficial da SBC no Overleaf:** na página inicial do Overleaf, clique em *New Project* → *Templates* e pesquise por **SBC Conferences Template** (ou baixe o pacote oficial pelo link do edital `http://tinyurl.com/sbc-template-artigos`, que contém `sbc-template.sty` e `sbc.bst`).
2. **Substitua o arquivo `.tex` principal do template:** abra o arquivo `.tex` principal do projeto no Overleaf (geralmente `sbc-template.tex` ou `main.tex`), **apague todo o conteúdo dele** e cole o conteúdo de `artigo_sbc/main.tex`.
   - *Atenção:* se você apenas fizer upload de `main.tex`, confira se ele não virou `main (1).tex` ou foi parar dentro de uma subpasta. Em caso de dúvida, copie e cole o texto diretamente no arquivo principal já configurado no Overleaf.
3. **Envie as referências e as figuras:**
   - Faça upload de `referencias.bib` na raiz do projeto.
   - Crie uma pasta chamada `figuras` no Overleaf e envie para dentro dela os 5 arquivos `.png` de `artigo_sbc/figuras/`.
4. **Confira o compilador:** em *Menu* (canto superior esquerdo), verifique se *Compiler* está em **pdfLaTeX** e *Main document* aponta para o arquivo onde você colou o artigo. Clique em **Recompile**.

> **Nota sobre o cabeçalho:** ajuste os e-mails institucionais em `\email{...}` caso deseje utilizar endereços diferentes dos placeholders `@ufv.br`.
