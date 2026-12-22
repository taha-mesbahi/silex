<p align="center"><img src="docs/mark.svg" width="56" alt=""></p>
<h1 align="center">Silex</h1>
<p align="center"><strong>Un moteur d’IA locale pour Mac Apple Silicon, écrit en Rust et Metal.</strong></p>
<p align="center"><a href="https://taha-mesbahi.github.io/silex/fr/">Site</a> · <a href="README.md">English</a> · <a href="#démarrage">Démarrage</a> · <a href="docs/architecture.md">Architecture</a> · <a href="benchmarks/README.md">Mesures</a> · <a href="docs/api.md">API</a> · <a href="SECURITY.md">Sécurité</a></p>

Silex fait tourner des modèles de langage sur ton Mac et montre le coût de chaque réponse : attente du premier token, tokens par seconde, mémoire et cache. Un seul exécutable contient le moteur, le chat et deux API. Il n’y a ni télémétrie ni compte à créer.

- **Écrit de zéro.** Silex génère ses propres noyaux Metal pour chaque modèle. Il ne repose ni sur MLX ni sur llama.cpp.
- **De grands modèles sur un portable.** `silex fit` indique ce que ton Mac peut lancer. Un modèle 30B à experts a tourné dans 6,2 Gio au lieu de 16,3, à une vitesse plus faible.
- **Les unités matricielles du M5.** Le premier token arrive environ deux fois plus vite qu’avec Silex 0.4.
- **Des chiffres honnêtes.** Chaque valeur renvoie aux données brutes, y compris quand MLX-LM gagne.

![Une conversation avec Qwen3 4B dans Silex, avec la vitesse, le contexte et le cache à droite](docs/chat-fr.png)

*Session réelle avec Qwen3 4B sur un M5 Pro, enregistrée avec la version 0.1.*

## Démarrage

Il faut un Mac Apple Silicon, [Rust stable](https://rustup.rs/) et les outils en ligne de commande de Xcode. Le premier modèle pèse 285 Mo.

```sh
git clone https://github.com/taha-mesbahi/silex
cd silex
./install.sh
export PATH="$HOME/.local/bin:$PATH"
silex pull qwen
silex serve --speculate 0 --open
```

Le chat s’ouvre sur [127.0.0.1:8787](http://127.0.0.1:8787). Ctrl+C l’arrête.

Ce petit modèle sert à essayer, mais il se répète. Pour discuter en français, prends Qwen3 4B (2,3 Go) :

```sh
silex pull qwen3
silex serve --model qwen3 --speculate 0 --open
```

### Sans Rust

La [dernière version](https://github.com/taha-mesbahi/silex/releases/latest) contient un programme déjà compilé pour Apple Silicon. Vérifie son empreinte, puis installe-le pour ton compte :

```sh
curl -LO https://github.com/taha-mesbahi/silex/releases/download/v0.5.0/silex-0.5.0-darwin-arm64.zip
curl -LO https://github.com/taha-mesbahi/silex/releases/download/v0.5.0/silex-0.5.0-darwin-arm64.zip.sha256
shasum -a 256 -c silex-0.5.0-darwin-arm64.zip.sha256
unzip silex-0.5.0-darwin-arm64.zip
cd silex-0.5.0-darwin-arm64
./install.sh
```

Continue avec `export PATH`, `silex pull` et `silex serve` ci-dessus. Le programme n’est pas notarisé par Apple. Si tu le télécharges avec un navigateur, macOS le bloque tant que tu ne l’autorises pas dans Réglages Système → Confidentialité et sécurité.

Depuis le dossier source, tu peux aussi double-cliquer sur `Install.command`, qui installe Silex et lance le chat.

## Le premier token en v0.5

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/first-token-fr.png">
  <img src="docs/first-token-fr.gif" alt="Attente du premier token sur un prompt de 2 000 tokens : 4,15 s pour Silex 0.4, 2,09 s pour Silex 0.5, 0,74 s pour MLX-LM">
</picture>

| Attente médiane du premier token | Prompt | Silex 0.4 | Silex 0.5 | MLX-LM |
|---|---:|---:|---:|---:|
| Dimensions de Qwen3 4B | 32 tokens | 93 ms | **42 ms** | 39 ms |
| | 128 tokens | 240 ms | **112 ms** | 66 ms |
| | 512 tokens | 893 ms | **470 ms** | 194 ms |
| | 2 000 tokens | 4 148 ms | **2 089 ms** | 743 ms |
| Dimensions de Qwen3 8B | 32 tokens | 183 ms | **66 ms** | 69 ms |
| | 512 tokens | 1 635 ms | **842 ms** | 341 ms |

Ces essais utilisent des poids aléatoires aux dimensions des vrais modèles, sur un M5 Pro de 48 Go. **MLX-LM reste plus rapide sur les longs prompts**, car il arrondit ses calculs à 16 bits. Silex coupe chaque valeur en deux moitiés de 16 bits : il faut un deuxième passage, mais la précision est conservée. La version 0.5 n’a pas encore été mesurée sur de vrais modèles. [Méthode, précision et limites](benchmarks/v0.5/README.md).

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/split-fr.png">
  <img src="docs/split-fr.gif" alt="Une activation est coupée en deux moitiés de 16 bits, multipliée par des poids 4 bits, puis additionnée en 32 bits. L’erreur relative est de 0,00000019, contre 0,00028 avec une seule moitié.">
</picture>

## Grands modèles et mémoire

```sh
silex fit
silex pull qwen3-30b-a3b
silex serve --model qwen3-30b-a3b --memory-mib 6400 --context 512 --speculate 0 --open
```

`silex fit` ne télécharge rien. Il lit la mémoire libre et montre comment chaque modèle tournerait. Quand un modèle ne tient pas, Silex lit ses couches sur le disque au fur et à mesure, ou garde seulement les experts utilisés récemment.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/experts-fr.png">
  <img src="docs/experts-fr.gif" alt="Silex garde 43 experts sur 128 par couche. La mémoire du processus passe de 16,28 à 6,19 Gio.">
</picture>

| Vrais modèles, v0.4 | Mémoire | Tokens/s | MLX-LM, tokens/s |
|---|---:|---:|---:|
| Qwen3 4B | 2,3 Gio | 73,6 | 75,7 |
| Qwen3 8B | 4,5 Gio | 35,3 | 29,3 |
| Qwen3 14B | 8,0 Gio | 18,1 | 15,8 |
| Qwen3 32B | 17,4 Gio | 6,9 | 6,5 |
| Qwen3 30B-A3B | 16,3 Gio | 113,1 | 59,3 |
| Qwen3 30B-A3B, petit cache d’experts | 6,2 Gio | 27,4 | |

Un prompt court, médianes de trois passages, dans un mode d’énergie plus lent que le tableau précédent. MLX-LM affiche le premier token plus tôt sur tous les modèles denses. [Tous les résultats et leurs limites](benchmarks/v0.4/README.md).

## En ligne de commande

```sh
silex run "Pourquoi le ciel est-il bleu ?" --model qwen3 --speculate 0
silex run "Trouve un nom de boulangerie" --model qwen3 --temperature 0.8 --top-p 0.9 --seed 7
silex inspect --model smol
silex bench "Explain binary search in detail" --runs 5 --speculate 0
```

Sans température, Silex choisit toujours le mot le plus probable. Les modèles 8B, 14B et 32B peuvent réfléchir avant de répondre avec `--think`. Les téléchargements reprennent après une coupure, et chaque fichier est vérifié par son empreinte SHA-256. [Liste des modèles](README.md#models).

Le serveur accepte les requêtes texte aux formats OpenAI et Anthropic, avec streaming, température, graine et séquences d’arrêt. [Routes, options et erreurs](docs/api.md).

## Limites

Silex est une version alpha.

- Une requête à la fois, en texte. Pas de GGUF, d’images, d’outils ni de traitement par lots.
- Qwen3, Qwen2, Qwen3-MoE et une partie de la famille Llama, avec un gabarit ChatML.
- Testé sur un seul M5 Pro. Les Mac M1 à M4 utilisent les noyaux précédents, contrôlés à chaque démarrage, et n’ont pas été mesurés.
- Vulkan est expérimental. CUDA compile mais n’a jamais tourné sur un GPU NVIDIA.
- L’API n’a pas de mot de passe et n’écoute que sur ta machine. Le cache des prompts est stocké en clair dans un dossier privé. `--disk-mib 0` le désactive. [Notes de sécurité](SECURITY.md).

[Architecture](docs/architecture.md) · [Protocole de mesure](benchmarks/README.md) · [Dépendances et modèles](NOTICE.md) · [Historique](CHANGELOG.md)

## Auteur

Fait par **[Taha MESBAHI](https://www.linkedin.com/in/tahamesbahi/)** ([LinkedIn](https://www.linkedin.com/in/tahamesbahi/), [GitHub](https://github.com/taha-mesbahi)).

Code sous [licence MIT](LICENSE). Les modèles, la police et les bibliothèques gardent leurs propres licences.
