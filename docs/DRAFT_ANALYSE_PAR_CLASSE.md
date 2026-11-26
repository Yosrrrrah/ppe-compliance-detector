# DRAFT — analyse par classe

> **À réécrire par l'étudiant avant remise.** Cette analyse descriptive ne remplace
> pas une discussion critique des erreurs et des limites du protocole.

Les résultats ci-dessous concernent le run `tuned_aug`, sélectionné selon sa
dernière mAP50-95 de validation. Les AP sont calculées sur le split test; elles
ne servent pas à choisir le modèle. Les effectifs viennent de
`reports/class_distribution.csv`.

| Classe | Boîtes test | Images test | AP test |
| --- | ---: | ---: | ---: |
| no_goggle | 50 | 42 | 0.2007 |
| no_helmet | 106 | 56 | 0.3361 |
| no_gloves | 163 | 60 | 0.4085 |
| no_vest | 70 | 53 | 0.5246 |
| forklift | 50 | 37 | 0.5850 |
| gloves | 283 | 107 | 0.6561 |
| goggles | 117 | 82 | 0.6725 |
| boots | 389 | 113 | 0.6741 |
| vest | 262 | 121 | 0.7373 |
| helmet | 229 | 117 | 0.7681 |
| Person | 343 | 148 | 0.8323 |

Les AP les plus faibles concernent `no_goggle`, `no_helmet` et `no_gloves`,
alors que `Person` obtient l'AP la plus élevée. Les classes de violation les
moins représentées comptent peu d'objets de test, en particulier `no_goggle`
(50 boîtes dans 42 images); leur estimation est donc sensible aux exemples
présents dans ce split. Cette observation ne permet pas, à elle seule,
d'attribuer l'écart à la rareté: il faudra examiner les prédictions et les
erreurs par classe avant de conclure.

À compléter par l'étudiant: discuter des faux positifs et faux négatifs observés,
du déséquilibre des classes, de la taille limitée du split test (150 images) et
des limites de l'association géométrique des violations aux personnes.
