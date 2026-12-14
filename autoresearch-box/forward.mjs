#!/usr/bin/env node
// Forwards a local TCP port to one host and port on the tailnet:
//
//   node forward.mjs 127.0.0.1:13307 <tailnet-host>:3307 [-- tailscale --socket <path>]
//
// With a tailscale command after `--`, each connection runs `<command> nc <host> <port>`, which
// dials through tailscaled; that is how a userspace-networking node reaches the tailnet, where no
// route exists for an ordinary connect. Without one, it connects directly, as a kernel-TUN node can.
// Clients such as the mariadb client then talk to the local port and need no proxy support.
import { spawn } from "node:child_process";
import net from "node:net";

function hostPort(text) {
  const at = text.lastIndexOf(":");
  const port = Number(text.slice(at + 1));
  if (at <= 0 || !Number.isInteger(port) || port <= 0 || port > 65535) throw new Error(`not host:port: ${text}`);
  return { host: text.slice(0, at), port };
}

const args = process.argv.slice(2);
const dash = args.indexOf("--");
const [listenAt, targetAt] = dash === -1 ? args : args.slice(0, dash);
const nc = dash === -1 ? [] : args.slice(dash + 1);
if (!listenAt || !targetAt) {
  console.error("usage: forward.mjs <listen-host:port> <target-host:port> [-- <tailscale command>]");
  process.exit(2);
}
const listen = hostPort(listenAt);
const target = hostPort(targetAt);

const server = net.createServer((client) => {
  if (nc.length === 0) {
    const upstream = net.connect(target.port, target.host);
    client.pipe(upstream).pipe(client);
    const end = () => {
      client.destroy();
      upstream.destroy();
    };
    upstream.on("error", end);
    client.on("error", end);
    return;
  }
  const child = spawn(nc[0], [...nc.slice(1), "nc", target.host, String(target.port)], { stdio: ["pipe", "pipe", "inherit"] });
  client.pipe(child.stdin);
  child.stdout.pipe(client);
  const end = () => {
    client.destroy();
    child.kill();
  };
  child.on("exit", () => client.end());
  child.on("error", end);
  child.stdin.on("error", end);
  client.on("error", end);
  client.on("close", () => child.kill());
});
server.on("error", (error) => {
  console.error(`forward: ${error.message}`);
  process.exit(1);
});
server.listen(listen.port, listen.host, () => {
  console.log(`forwarding ${listen.host}:${listen.port} to ${target.host}:${target.port}${nc.length ? " through tailscale nc" : ""}`);
});
for (const signal of ["SIGTERM", "SIGINT"]) process.on(signal, () => process.exit(0));
