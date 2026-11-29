"""Interface de démonstration (Gradio).

    python app.py            puis ouvrir http://127.0.0.1:7860

Avec un LLM :  LLM_PROVIDER=ollama python app.py   (ou LLM_PROVIDER=watsonx)
Sans LLM, l'application fonctionne aussi : la réponse est un texte fixe
rempli avec les mêmes chiffres vérifiés, et la recherche se fait par TF-IDF.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import gradio as gr  # noqa: E402

from finreports.demo import resources  # noqa: E402
from finreports.qa import DEFAULT_QUESTION  # noqa: E402
from finreports.ui_logic import analyse, evaluation_view, extraction_view  # noqa: E402

COMPANIES = list(resources().reports)

INTRO = """# Analyse financière des sociétés cotées marocaines
Chiffres extraits des rapports financiers annuels publiés sur le site de l'AMMC, contrôlés,
puis commentés par un assistant qui **cite ses sources** : chaque chiffre renvoie à sa page,
chaque explication à un passage du rapport. Le modèle de langage n'écrit aucun chiffre lui-même."""

METHOD = """### Comment ça marche
1. **Extraction** : lecture des tableaux du bilan et du compte de produits et charges consolidés
   (coordonnées des mots dans le PDF), unité, exercice de chaque colonne.
2. **Contrôles** : actif = passif, signes, unité déduite, variations > 50 %, marge inhabituelle.
   Une *erreur* est certaine ; une *alerte* demande une vérification humaine.
3. **Évaluation** : comparaison avec des valeurs relevées à la main, par méthode (règles / LLM).
4. **Assistant (RAG)** : recherche des passages dans le seul rapport de la société choisie,
   rédaction par le LLM avec des identifiants de faits (ex. `{CA_TGCC_2025}`) que le code
   remplace par les montants vérifiés. Le LLM ne voit aucune valeur (seulement le sens des
   évolutions, et des passages dont les nombres sont masqués) ; une réponse contenant un
   chiffre écrit à la main est refusée.

Limites : 3 rapports, carte des pages des états financiers faite à la main, normes marocaines (CNC).
Outil de démonstration, pas un conseil en investissement."""

with gr.Blocks(title="Rapports financiers marocains — IA sourcée") as demo:
    gr.Markdown(INTRO)
    with gr.Tab("Assistant"):
        with gr.Row():
            company = gr.Dropdown(COMPANIES, value=COMPANIES[0], label="Société", scale=1)
            question = gr.Textbox(value=DEFAULT_QUESTION, label="Question", scale=4)
        run = gr.Button("Analyser", variant="primary")
        answer = gr.Markdown()
        facts = gr.Dataframe(label="Chiffres cités et leur source", interactive=False)
        proofs = gr.Markdown()
        with gr.Row():
            fact_img = gr.Image(label="Preuve 1 — le chiffre dans l'état financier", type="pil")
            passage_img = gr.Image(label="Preuve 2 — le passage cité", type="pil")
        with gr.Accordion("Passages retrouvés dans le rapport", open=False):
            passages = gr.Markdown()
        run.click(analyse, [company, question], [answer, facts, fact_img, passage_img, proofs, passages])
    with gr.Tab("Données extraites"):
        company2 = gr.Dropdown(COMPANIES, value=COMPANIES[0], label="Société")
        table = gr.Dataframe(interactive=False)
        notes = gr.Markdown()
        company2.change(extraction_view, company2, [table, notes])
        demo.load(extraction_view, company2, [table, notes])
    with gr.Tab("Évaluation"):
        eval_table = gr.Dataframe(interactive=False)
        eval_note = gr.Markdown()
        demo.load(evaluation_view, None, [eval_table, eval_note])
    with gr.Tab("Méthode"):
        gr.Markdown(METHOD)

if __name__ == "__main__":
    demo.launch()
