# Analyse financière des sociétés cotées marocaines par IA

Extraction des états financiers à partir des rapports annuels publiés sur le site de l'AMMC,
contrôles qualité, évaluation chiffrée, et assistant RAG qui commente les résultats **en citant
ses sources** : chaque chiffre renvoie à sa page, chaque explication à un passage du rapport.

Cas d'usage visé : un analyste crédit ou financier qui doit lire plusieurs rapports de 200 pages
pour comparer des sociétés. L'outil retrouve les chiffres clés, signale ce qui doit être vérifié,
et permet de remonter à la page d'origine en un clic.

**Version 1 :** trois sociétés cotées du BTP (SGTM, TGCC, Jet Contractors), exercice 2025
avec comparatif 2024, comptes consolidés en normes marocaines (CNC).

## Résultats

| Société | Chiffre d'affaires 2025 | Variation | Résultat d'exploitation 2025 | Marge d'exploitation 2025 (2024) | Résultat net 2025 | Capitaux propres / total bilan |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SGTM | 15 165,5 M MAD | +36,6 % | 1 951,6 M MAD | 12,9 % (12,7 %) | 1 341,9 M MAD | 21,3 % |
| TGCC | 11 931,2 M MAD | +57,1 % | 2 259,3 M MAD | 18,9 % (12,0 %) | 1 161,2 M MAD | 31,2 % |
| Jet Contractors | 3 648,8 M MAD | +17,0 % | 435,3 M MAD | 11,9 % (9,7 %) | 224,7 M MAD | 22,6 % |

- **42 valeurs extraites** (7 indicateurs × 2 exercices × 3 sociétés), chacune avec sa page,
  sa ligne, sa colonne et le montant tel qu'il est écrit dans le rapport.
- **Contrôles :** 0 erreur, 16 alertes. 14 alertes pour Jet Contractors dont les tableaux
  n'indiquent pas l'unité (elle est déduite des centimes, puis signalée) ; 2 alertes pour TGCC
  (chiffre d'affaires +57 %, capitaux propres +176 %), que le rapport explique par
  l'augmentation de capital de 2,2 Md MAD ouverte au public et l'intégration de STAM VIAS.
### Évaluation : règles contre LLM

Comparaison avec un jeu de référence de 42 valeurs vérifiées à la main dans les PDF
(`data/reference/reference.csv`), à 0,1 % près. Le LLM est **Llama 3.2 3B**, exécuté en local
avec Ollama sur un ordinateur portable, sans carte graphique.

| Méthode | Automatique | Après revue humaine |
| --- | ---: | ---: |
| Règles | 42/42 | 42/42 |
| LLM (Llama 3.2 3B, local) | 40/42 | 42/42 |

Ce que montrent les erreurs du LLM :

1. **Premier essai, un tableau à la fois :** 40/42. Le compte de résultat de Jet Contractors
   s'étend sur deux pages. Sur la première, sans ligne « résultat net », le modèle a choisi
   « résultat financier » au lieu de répondre qu'il ne trouvait pas. Aucun contrôle ne l'a vu :
   une marge nette de −2,5 % reste plausible.
2. **Correction : le modèle reçoit l'état financier entier.** Le résultat net devient juste,
   mais le modèle prend cette fois la ligne « trésorerie actif » pour le total de l'actif de
   Jet Contractors. Toujours 40/42, mais **le contrôle actif = passif signale l'erreur**.
3. **Revue humaine des seules valeurs en erreur de contrôle :** 4 valeurs sur 42 à relire,
   2 corrigées à partir de la page 60 (`data/review/corrections.csv`), soit 42/42.

Le détail valeur par valeur est dans `data/processed/evaluation_detail.csv`.

Ces scores sont mesurés sur les rapports qui ont servi à mettre au point les règles et la
correction du prompt. Ils montrent que la chaîne fonctionne de bout en bout ; ils ne mesurent
pas la généralisation à d'autres sociétés (voir Limites).

### Exemple : la preuve d'un chiffre

Les montants utilisés sont surlignés directement sur la page du rapport (TGCC, page 96) :

![Compte de produits et charges consolidé de TGCC, montants surlignés](docs/images/preuve_tgcc_cpc.png)

### Exemple : l'assistant

Question posée sur SGTM. La réponse est rédigée par Llama 3.2 3B en local et les passages sont
retrouvés par embeddings (bge-m3) dans Chroma. Les montants viennent de l'extraction, avec leur
page ; l'explication vient du passage cité [P1], affiché à droite.

![Réponse de l'assistant sur SGTM, avec le chiffre surligné dans le compte de résultat et le passage cité](docs/images/assistant_sgtm.png)

La vérification contrôle les chiffres et les citations, pas le sens des phrases : ici, le modèle
rattache la « gestion maîtrisée des coûts » à la hausse du chiffre d'affaires, alors que le
rapport la cite pour expliquer la rentabilité. C'est pour cela que chaque explication est
affichée à côté de son passage.

## Comment ça marche

```mermaid
flowchart LR
    A[Rapports PDF<br/>AMMC] --> B[Lecture des tableaux<br/>coordonnées des mots]
    B --> C[Valeurs + preuves<br/>page, ligne, colonne]
    C --> D{Contrôles<br/>erreurs / alertes}
    D --> R[Revue humaine<br/>valeurs en erreur]
    R --> E[(SQLite + CSV)]
    E --> F[Évaluation<br/>règles vs LLM]
    A --> G[Passages du texte<br/>société, exercice, page]
    G --> H[Recherche filtrée<br/>TF-IDF ou embeddings]
    E --> I[Faits vérifiés<br/>CA_TGCC_2025...]
    H --> J[LLM : rédaction<br/>avec identifiants]
    I --> J
    J --> K{Vérification<br/>aucun chiffre inventé}
    K --> L[Réponse sourcée<br/>Gradio]
```

1. **Extraction.** Une carte (`data/document_map.json`) indique la page et la zone de chaque état
   financier. Les tableaux sont reconstruits à partir des coordonnées des mots (pdfplumber) :
   colonnes de montants alignées à droite, en-têtes d'exercice, unité (« en milliers de dirhams »).
2. **Deux méthodes pour reconnaître les lignes.** Des règles (expressions et mots exclus, par
   exemple ne jamais prendre le résultat « part du groupe »), et un LLM qui reçoit la liste des
   libellés de l'état financier entier et renvoie un **numéro de ligne** en JSON. Dans les deux
   cas, le montant est lu par le même code : le modèle ne recopie jamais un chiffre.
3. **Contrôles.** Une *erreur* est certaine (actif ≠ passif, chiffre d'affaires négatif) ;
   une *alerte* demande une vérification humaine (unité déduite, variation de plus de 50 %,
   marge hors de [-50 %, +50 %], chiffre différent d'un rapport à l'autre).
4. **Revue humaine.** Seules les valeurs en *erreur* de contrôle sont présentées à la personne
   qui relit ; ses corrections (montant lu dans le PDF, page, nom) sont enregistrées dans
   `data/review/corrections.csv`, puis les contrôles sont relancés.
5. **Évaluation.** Comparaison avec un jeu de référence vérifié à la main, à 0,1 % près,
   publiée séparément par méthode (règles / LLM) et par étape (automatique / après revue).
6. **Assistant RAG.** Les passages sont recherchés **uniquement** dans le rapport de la société
   demandée. Le LLM ne voit aucune valeur : il reçoit l'identifiant de chaque fait, son libellé
   et le sens de son évolution calculé en Python (en hausse, en baisse), et les nombres des
   passages sont masqués. Il écrit les montants sous forme d'identifiants (`{CA_TGCC_2025}`),
   que le code remplace par les valeurs vérifiées. Une réponse qui contient un chiffre écrit à la main,
   un identifiant inconnu ou un passage inexistant est refusée ; après un second refus, on
   utilise un texte fixe. Sans LLM configuré, l'application fonctionne aussi.

## Pièges rencontrés dans les PDF

- **Doubles pages :** deux pages imprimées côte à côte sur une page PDF ; chaque moitié est lue séparément.
- **Couche de texte répétée :** la page 60 du rapport de Jet Contractors contient 18 copies
  superposées du bilan actif. Les copies sont repérées et retirées avant la lecture du tableau.
- **Signe moins éloigné du nombre :** « - … 92 134 308,37 » ; le signe est rattaché à la colonne
  du montant et non à la ligne.
- **Unité absente :** les tableaux de Jet Contractors n'indiquent pas l'unité ; elle est déduite
  (montants avec centimes = dirhams) et signalée comme alerte plutôt qu'affirmée.
- **Libellés différents d'une société à l'autre :** TGCC présente un « résultat opérationnel »
  là où les autres écrivent « résultat d'exploitation ».
- **Un état financier sur deux pages :** le compte de résultat de Jet Contractors commence page 61
  et se termine page 62 ; c'est ce qui a trompé le LLM au premier essai (voir Évaluation).

## Limites

- Trois rapports seulement, et la carte des pages des états financiers est faite à la main.
  Prochaine étape : détecter automatiquement ces pages, puis ajouter des sociétés d'autres
  secteurs pour mesurer la généralisation sur des rapports jamais vus.
- Comptes consolidés en normes marocaines (CNC) uniquement ; les banques et assurances ont
  des états de synthèse différents et ne sont pas couvertes.
- Le LLM testé est petit (3 milliards de paramètres, sur processeur) : il se trompe encore sur
  2 valeurs. Un modèle plus grand (Llama 3.1 8B, Granite sur watsonx) reste à mesurer.
- La recherche TF-IDF (mode sans modèle) remonte parfois des passages peu utiles. Avec Ollama,
  la recherche se fait par embeddings multilingues (bge-m3) ; comparer les deux recherches sur
  un jeu de questions annotées reste à faire.
- La vérification porte sur les chiffres et les citations, pas sur le sens des explications
  (voir l'exemple SGTM). Prochaine étape : évaluer les réponses sur des questions annotées.
- Outil de démonstration : il aide à lire les rapports, ce n'est pas un conseil en investissement.

## Lancer le projet

```bash
python -m venv .venv
source .venv/bin/activate                 # Windows : .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
# Télécharger les 3 rapports dans data/raw/ (voir data/raw/README.md)

python -m pytest                          # 56 tests
python -m finreports.cli extract          # extraction + contrôles
python -m finreports.cli evaluate         # évaluation
python -m finreports.cli index            # passages pour le RAG
python -m finreports.cli ask TGCC         # question en ligne de commande
```

Partie IA (interface et LLM) :

```bash
pip install -r requirements-ai.txt
cp .env.example .env                      # choisir Ollama (local) ou IBM watsonx
ollama pull llama3.2:3b && ollama pull bge-m3   # si Ollama (modèle réglé dans .env)
python -m finreports.cli extract-llm      # extraction assistée par LLM
python -m finreports.cli review           # liste les valeurs en erreur, applique les corrections
python -m finreports.cli evaluate         # règles vs LLM, avant et après revue
python app.py                             # interface sur http://127.0.0.1:7860
```

Au premier lancement avec des embeddings, `app.py` crée les vecteurs des passages par petits
lots (quelques minutes sur processeur) et les enregistre dans `data/processed/chroma/`. Les
lancements suivants les réutilisent ; une base incomplète est reconstruite automatiquement.

Sur un Mac Intel, si `pip` échoue en compilant `cryptography`, ajouter `--only-binary=cryptography`
aux commandes `pip install` : pip prend alors la dernière version disponible déjà compilée.

`pdftotext` (poppler, `brew install poppler` sur Mac) améliore l'ordre de lecture des pages
de texte à plusieurs colonnes ; sans lui, le projet utilise pdfplumber.

## Structure

```
src/finreports/
  layout.py         reconstruction des tableaux (lignes, colonnes, copies superposées)
  extract_rules.py  extraction par règles      extract_llm.py  extraction assistée par LLM
  indicators.py     définition des 7 indicateurs et des libellés acceptés
  schema.py         modèle de données (Pydantic) : valeur + preuve
  controls.py       erreurs et alertes          evaluation.py  comparaison à la référence
  documents.py      passages pour le RAG        retrieval.py   TF-IDF / embeddings + Chroma
  qa.py             faits, rédaction contrôlée, vérification de la réponse
  proof.py          images de preuve (montants surlignés)
  llm.py            Ollama, watsonx ou aucun modèle
app.py              interface Gradio
data/document_map.json        pages des états financiers
data/reference/reference.csv  jeu de référence vérifié à la main
data/review/corrections.csv   corrections de la revue humaine
data/processed/               résultats (CSV, SQLite)
```

## Sources

Rapports financiers annuels 2025 de SGTM, TGCC et Jet Contractors, publiés par l'Autorité
Marocaine du Marché des Capitaux : https://www.ammc.ma/fr/liste-etats-financiers-emetteurs
