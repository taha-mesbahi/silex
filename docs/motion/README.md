# README animations

Source of the animated figures. Silex itself does not use it. The numbers come from [`benchmarks`](../../benchmarks/README.md).

```sh
npm install
mkdir -p public && cp ../../web/space-grotesk.woff2 public/
npx remotion render src/index.tsx first-token ../first-token-en.gif --codec=gif --props='{"lang":"en"}'
```

Compositions: `first-token`, `split`, `experts`. Languages: `en`, `fr`. The still `social` is the repository preview image. [Remotion](https://www.remotion.dev/docs/license) has its own license, free for individuals.
