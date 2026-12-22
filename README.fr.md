<p align="center"><img src="docs/mark.svg" width="56" alt=""></p>
<h1 align="center">Silex</h1>
<p align="center"><strong>Un moteur d’inférence local en Rust qui montre le coût de chaque réponse.</strong></p>
<p align="center"><a href="README.md">English</a> · <a href="docs/architecture.md">Architecture</a> · <a href="benchmarks/v0.3/README.md">Mesures</a> · <a href="docs/api.md">API</a></p>

Silex charge les poids du modèle, compile ses propres noyaux Metal et génère le texte sur la machine. Le chat affiche le débit, le temps avant le premier token, les propositions acceptées et le nombre de tokens relus en RAM ou sur disque.

**Nouveauté de la v0.3** · Sur notre M5 Pro, les nouveaux noyaux Q4 dépassent MLX-LM en débit médian sur quatre tâches avec Qwen3 4B. MLX-LM affiche le premier token plus tôt. [Voir les résultats et les limites](#génération-classique-en-v03).

![Une réponse de Qwen3 4B sur Mac avec les performances du moteur Silex v0.1](docs/chat-fr.png)

## Lancer le chat

Sur Mac, ouvre `Install.command` depuis le dossier du projet ou l’archive compilée. La version source demande [Rust stable](https://rustup.rs/) et les outils en ligne de commande de Xcode. L’archive compilée fonctionne sans Rust. Elle ne bénéficie pas de la notarisation Apple.

L’installation place le binaire dans `~/.local/bin` et crée le lanceur `~/Applications/Silex.command`. Le lanceur macOS active la génération classique. Le premier démarrage utilise Qwen2.5 0,5B, environ 285 Mo, sauf si Qwen3 est déjà téléchargé.

Pour discuter en français, je recommande **Qwen3 4B**. Le modèle de démonstration a tendance à se répéter. Depuis le dossier source, les commandes suivantes installent Silex et téléchargent environ 2,3 Go.

```sh
./install.sh
export PATH="$HOME/.local/bin:$PATH"
silex pull qwen3
silex serve --model qwen3 --speculate 0 --open
```

Le chat s’ouvre sur [127.0.0.1:8787](http://127.0.0.1:8787). Laisse le terminal ouvert pendant la conversation. Ctrl+C arrête le serveur.

## Génération classique en v0.3

Sur un M5 Pro de 48 Go, la v0.3 réduit de **15 à 18 %** l’attente du premier token par rapport à la v0.2. Le débit médian après ce premier token dépasse celui de MLX-LM de **1,3 à 12,8 %** selon le test. Les trois moteurs utilisent les mêmes poids de Qwen3 4B Instruct 2507, une seule requête, sans spéculation ni réutilisation du préfixe.

| Qwen3 4B · débit médian en tokens/s | Silex 0.2 | Silex 0.3 | MLX-LM | Premier token 0.3 / MLX-LM |
|---|---:|---:|---:|---:|
| Arc-en-ciel · 96 tokens | 49,7 | **58,7** | 53,2 | 275 / 107 ms |
| Renommage Python · 87 tokens | 58,7 | **63,0** | 55,8 | 499 / 208 ms |
| Explication en français · 128 tokens | 51,5 | **59,6** | 54,7 | 320 / 156 ms |
| Fiche d’atelier · 256 tokens | 49,5 | **54,5** | 53,8 | 500 / 179 ms |

Nous avons effectué six ou huit passages par moteur en inversant l’ordre à mi-parcours. MLX-LM termine plus tôt le code et la fiche d’atelier. Sur les deux autres demandes, les temps totaux diffèrent de moins de 1,3 %. Les faibles écarts et les variations entre passages invitent à refaire les essais sur ton Mac. [Protocole, mesures brutes et commandes](benchmarks/v0.3/README.md).

**Fidélité des réponses.** Sur les 14 cas de référence, les 696 tokens générés sont identiques à ceux de la v0.2. Sur la nouvelle fiche d’atelier, la réponse change après 134 tokens identiques. Le noyau rapide modifie les arrondis en FP32. Avec `--backend metal-strict`, le moteur conserve l’ordre de calcul précédent et retrouve les 952 tokens des 15 cas. [Vérifications de qualité et limites](benchmarks/v0.3/README.md#quality-checks).

## Ce qui change dans le moteur

- Pendant la lecture du prompt, le GPU décompresse les blocs Q4 de 8 × 8 directement dans ses registres. Le dernier bloc est traité par groupes de quatre positions.
- Le noyau Q4 partage les lectures et les sommes partielles entre plusieurs lignes sur les modèles larges. La fusion des projections Q/K/V et des deux branches de SwiGLU élimine 108 lancements de noyaux par token sur Qwen3 4B. Les sommes restent en FP32.
- En génération classique, `--speculate 0` active la boucle de décodage sur GPU. Chaque token dépend du résultat réel du calcul précédent.
- Le cache garde les clés et valeurs de l’attention en INT8, y compris la page partielle à la fin de la question. Pour un prompt de 46 tokens, le moteur peut en restaurer 45 et recalculer le dernier.
- Pour une réponse qui recopie une partie du texte fourni, `--speculate 4` active la recherche de propositions dans le contexte. Ce réglage reste celui de la ligne de commande par défaut. Les [mesures de la v0.1](benchmarks/README.md#code-edit) détaillent ce cas et les gains du cache.

## Expérimenter

```sh
silex run "Pourquoi le ciel est-il bleu ?" --model qwen3 --speculate 0 --backend metal-strict
silex pull smol
silex inspect --model smol
silex run "What is a compiler?" --model smol --precision mixed --json
silex bench "Explain binary search in detail" --speculate 0
silex bench "Explain binary search in detail" --speculate 0 --reuse
```

Le modèle `smol` arrive en BF16. Silex estime l’erreur du Q4 sur un échantillon de chaque matrice et protège certaines projections en Q8. Les modèles MLX déjà compressés gardent leur précision. Cette règle expérimentale est indépendante des recettes Unsloth.

Les routes [`/v1/chat/completions` et `/v1/messages`](docs/api.md) prennent en charge le texte et le streaming SSE. La version actuelle sert une requête à la fois avec un décodage glouton. Les outils, le multimodal et le GGUF restent à développer.

Les chemins Metal et CPU ont été exécutés sur Mac. Les projections Vulkan ont été testées avec MoltenVK. La prise en charge CUDA a été compilée côté Rust et attend une validation sur GPU NVIDIA. Le routage MoE sur CPU a été testé avec un modèle miniature synthétique.

Les pages KV persistent en clair dans `~/Library/Caches/silex/prefix-v1` sur macOS. Pour empêcher leur lecture et leur écriture, ajoute `--disk-mib 0`. Pour désactiver aussi la réutilisation en mémoire, ajoute `--ram-mib 0`. Le serveur local n’a pas d’authentification.

[Architecture et limites](docs/architecture.md) · [Dépendances et modèles](NOTICE.md)


## Licence

Le code de Silex est distribué sous [licence MIT](LICENSE). Les modèles, la police et les dépendances conservent leurs licences respectives.
