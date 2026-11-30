// Serve the synthetic file's catalogue size along with its bytes.
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

export function synthCatalogue(tmp, key, bytes) {
  const catalogue = readFileSync(new URL("../../room/models.js", import.meta.url), "utf8");
  const file = join(tmp, "models.js");
  writeFileSync(file, catalogue + `\nFILES[${JSON.stringify(key)}] = { bytes: ${bytes} };\n`);
  return file;
}
