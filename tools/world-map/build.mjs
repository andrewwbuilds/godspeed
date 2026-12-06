import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const path = name => fileURLToPath(new URL(name, import.meta.url));
const [html, css, snapshot, font, threeLicense, fontLicense, bundle] = await Promise.all([
  readFile(path('src/index.html'), 'utf8'),
  readFile(path('src/style.css'), 'utf8'),
  readFile(path('dist/snapshot.json'), 'utf8'),
  readFile(path('node_modules/@fontsource/instrument-serif/files/instrument-serif-latin-400-normal.woff2')),
  readFile(path('node_modules/three/LICENSE'), 'utf8'),
  readFile(path('node_modules/@fontsource/instrument-serif/LICENSE'), 'utf8'),
  build({
    entryPoints: [path('src/atlas.mjs')],
    nodePaths: [path('node_modules/')],
    bundle: true,
    platform: 'browser',
    format: 'iife',
    minify: true,
    target: 'es2022',
    write: false,
  }),
]);

const page = html
  .replace('/* STYLES */', () => css.replace('/* FONT */', font.toString('base64')))
  .replace('/* SNAPSHOT */', () => snapshot.replaceAll('<', '\\u003c'))
  .replace('/* APP */', () => bundle.outputFiles[0].text);
const licenses = `\n<!--\n${threeLicense}\n${fontLicense}\n-->\n`;
await mkdir(path('dist/'), { recursive: true });
await writeFile(path('dist/godseed-map.html'), page + licenses, 'utf8');
