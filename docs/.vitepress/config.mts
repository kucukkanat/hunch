import { defineConfig } from "vitepress";

export default defineConfig({
  title: "Hunch",
  description: "Post-train Needle 3 on your own tasks, in the browser on WebGPU or natively: typed answers with probabilities, tool calls and embeddings.",
  base: "/hunch/",
  cleanUrls: true,
  lastUpdated: false,
  head: [["link", { rel: "icon", href: "/hunch/favicon.svg" }]],
  themeConfig: {
    nav: [
      { text: "Guide", link: "/guide/getting-started" },
      { text: "Reference", link: "/reference/http" },
      { text: "Playground", link: "https://kucukkanat.com/hunch/playground/", target: "_self" },
    ],
    sidebar: [
      {
        text: "Guide",
        items: [
          { text: "Install", link: "/guide/install" },
          { text: "Getting started", link: "/guide/getting-started" },
          { text: "Questions and answers", link: "/guide/questions" },
          { text: "Tools and embeddings", link: "/guide/tools" },
          { text: "Training", link: "/guide/training" },
          { text: "Teachers and feedback", link: "/guide/teachers" },
          { text: "Models", link: "/guide/models" },
          { text: "Rust", link: "/guide/rust" },
        ],
      },
      {
        text: "Reference",
        items: [
          { text: "HTTP server", link: "/reference/http" },
          { text: "CLI", link: "/reference/cli" },
          { text: "TypeScript API", link: "/reference/typescript" },
          { text: "Bundle format", link: "/reference/bundle" },
          { text: "Errors and warnings", link: "/reference/errors" },
        ],
      },
    ],
    socialLinks: [{ icon: "github", link: "https://github.com/kucukkanat/hunch" }],
    search: { provider: "local" },
    outline: [2, 3],
  },
});
