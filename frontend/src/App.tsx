import { useEffect, useState } from "react";
import { getInfo, type Info } from "./lib/api";
import { Ask } from "./screens/Ask";
import { Inspector } from "./screens/Inspector";
import { Metrics } from "./screens/Metrics";

const SCREENS = { ask: "Ask", inspector: "Inspector", metrics: "Metrics" } as const;
type Screen = keyof typeof SCREENS;

function currentScreen(): Screen {
  const name = window.location.hash.slice(2);
  return name in SCREENS ? (name as Screen) : "ask";
}

export function App() {
  const [screen, setScreen] = useState(currentScreen);
  const [info, setInfo] = useState<Info | null>(null);

  useEffect(() => {
    const update = () => setScreen(currentScreen());
    window.addEventListener("hashchange", update);
    getInfo().then(setInfo, () => {});
    return () => window.removeEventListener("hashchange", update);
  }, []);

  return (
    <>
      <nav>
        <strong>RepoLens</strong>
        {Object.entries(SCREENS).map(([name, title]) => (
          <a key={name} href={`#/${name}`} aria-current={screen === name ? "page" : undefined}>
            {title}
          </a>
        ))}
        {info && (
          <a
            className="repo"
            href={`https://github.com/${info.repo}/tree/${info.commit_sha}`}
            target="_blank"
            rel="noreferrer"
          >
            {info.repo} <code>{info.commit_sha.slice(0, 7)}</code>
          </a>
        )}
      </nav>
      <main>
        {/* Stays mounted, so the conversation and a running answer survive a look at another tab. */}
        <div hidden={screen !== "ask"}>
          <Ask demo={info?.demo} />
        </div>
        {screen === "inspector" && <Inspector />}
        {screen === "metrics" && <Metrics />}
      </main>
    </>
  );
}
