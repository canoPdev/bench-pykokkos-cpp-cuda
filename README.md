# Campagne bench-pykokkos-cpp-cuda (canoP studio)

Dépôt git de la campagne, tenu par canoP studio : chaque lancement d'un run y fait un commit.

Versionné :

- `physics/` : la physique de la campagne, tous les fichiers Python compilés par pykokkos au
  lancement des runs. Copiée des sources de canoP à la création de la campagne : la physique de la
  campagne se modifie ici, pas dans les sources de canoP.
- `workspace/<id>/` : l'ini de chaque run, sa vue (`canoP_view.py`, `canoP_fields.py`), son point
  d'état et son document signac (`signac_statepoint.json`, `signac_job_document.json`).
- `analysis.py` (onglet Analyse), le projet signac-flow (`project.py`, `templates/`),
  `.signac/config` et `signac_project_document.json` (ini de base, balayage, réglages de la
  dernière soumission).

Non versionné : les sorties et les journaux des runs, `workspace/<id>/canoP_physics/`.

## Un lancement

1. Si `physics/` a changé depuis le lancement précédent, commit « physique : ... ».
2. En tête de l'ini du run, des lignes `# [canoP studio]` : le commit de canoP (celui de la
   compilation de l'exécutable) et le commit de la physique (dans ce dépôt).
3. La physique de ce commit est copiée dans `workspace/<id>/canoP_physics/` ; le job la lit par la
   variable `CANOP_PHYSICS_DIR`. Modifier `physics/` ensuite ne change pas un run déjà lancé.
4. Commit « lancement : ... » : les ini, vues et documents.

Le document signac de chaque run (`signac_job_document.json`) garde aussi les deux commits
(`canop`, `physics`).

## Reproduire

1. canoP au commit noté dans l'ini du run, compilé par le studio :

       git clone <dépôt de canoP> canoP
       git -C canoP checkout <commit de canoP>
       git -C canoP submodule update --init --recursive

2. Ce dépôt dans les campagnes de ce canoP (le dossier `_campaigns` à côté du dossier de
   compilation, `_build` par défaut) :

       git clone <ce dépôt> canoP/_campaigns/bench-pykokkos-cpp-cuda

   Pour la physique d'un lancement plus ancien : `git checkout <commit>` puis une branche
   (`git switch -c reproduction`). Le studio ne lance pas depuis un commit détaché.
3. Dans le studio, campagne bench-pykokkos-cpp-cuda : « Préparer à nouveau » remet les runs soumis sans aucun
   fichier (ceux du clone) à l'état préparé, puis « Lancer les runs préparés ». Un run seul :
   onglet Run, « Lancer ».
