// Run: npm install --no-audit --no-fund && node measure.mjs
import {build} from "esbuild";
import {gzipSync} from "node:zlib";
import {readFileSync} from "node:fs";
import {entries} from "./entries.mjs";

const versions = JSON.parse(readFileSync("package.json", "utf8")).dependencies;
console.log("esbuild", versions.esbuild, "| bundle=true minify=true format=esm platform=browser external=react,react-dom");
console.log("| import | min KB | min+gzip KB |\n|---|---:|---:|");
for (const [name, contents] of Object.entries(entries)) {
  const out = await build({stdin: {contents, resolveDir: process.cwd(), loader: "js"},
    bundle: true, minify: true, format: "esm", platform: "browser", write: false,
    logLevel: "silent", external: ["react", "react-dom"], define: {"process.env.NODE_ENV": '"production"'}});
  const code = out.outputFiles[0].contents;
  console.log(`| ${name} | ${(code.length / 1024).toFixed(1)} | ${(gzipSync(code).length / 1024).toFixed(1)} |`);
}
