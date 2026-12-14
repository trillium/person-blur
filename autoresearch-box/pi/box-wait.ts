/**
 * pi -p sends its messages one after another and exits after the last, aborting whatever still
 * runs. /autoresearch returns before the loop it starts has run, so `pi -p "/autoresearch ..."`
 * alone ends the loop at once. Sent as the next message, /box-wait-until-settled returns only
 * after that loop's agent run has settled:
 *
 *   pi -p --approve -e autoresearch-box/pi/box-wait.ts "/autoresearch <goal>" /box-wait-until-settled
 *
 * The name is the box's own so it never clashes with a project extension that registers the
 * same wait under another name.
 */
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

export default function (pi: ExtensionAPI) {
  let settledOnce = false;
  let wake: (() => void) | undefined;

  pi.on("agent_settled", () => {
    settledOnce = true;
    wake?.();
  });

  pi.registerCommand("box-wait-until-settled", {
    description: "Return once the agent run the previous command started has settled (for pi -p)",
    handler: async (_args, ctx) => {
      // The run /autoresearch sends may not have started when this command runs, so an idle
      // session counts as done only once some run has settled.
      while (!settledOnce || !ctx.isIdle()) {
        await new Promise<void>((resolve) => {
          wake = resolve;
        });
      }
    },
  });
}
