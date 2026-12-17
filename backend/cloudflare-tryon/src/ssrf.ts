export class InputError extends Error {
  constructor(message: string, readonly statusCode = 400, readonly code = "INVALID_INPUT") {
    super(message);
  }
}

function isIpLiteral(hostname: string): boolean {
  const host = hostname.toLowerCase().replace(/^\[|\]$/g, "");
  return host.includes(":") || /^\d{1,3}(?:\.\d{1,3}){3}$/.test(host) || /^\d+$/.test(host);
}

export function allowedGarmentHosts(supabaseUrl: string, configured: string): Set<string> {
  const hosts = new Set<string>();
  try {
    hosts.add(new URL(supabaseUrl).hostname.toLowerCase());
  } catch {
    throw new InputError("SUPABASE_URL is invalid", 503, "SERVER_CONFIGURATION_ERROR");
  }
  for (const host of configured.split(",")) {
    const normalized = host.trim().toLowerCase().replace(/\.$/, "");
    if (!normalized) continue;
    if (normalized.includes("*") || normalized.includes("/") || isIpLiteral(normalized)) {
      throw new InputError("GARMENT_URL_HOST_ALLOWLIST must contain exact DNS hostnames");
    }
    hosts.add(normalized);
  }
  return hosts;
}

export function validateGarmentUrl(raw: string, hosts: Set<string>): URL {
  let url: URL;
  try {
    url = new URL(raw);
  } catch {
    throw new InputError("Garment image URL is invalid");
  }
  const hostname = url.hostname.toLowerCase().replace(/\.$/, "");
  if (
    url.protocol !== "https:" ||
    url.username ||
    url.password ||
    (url.port && url.port !== "443") ||
    url.hash ||
    isIpLiteral(hostname) ||
    hostname === "localhost" ||
    hostname.endsWith(".localhost") ||
    hostname.endsWith(".local") ||
    hostname.endsWith(".internal") ||
    !hosts.has(hostname)
  ) {
    throw new InputError("Garment image URL is not permitted");
  }
  return url;
}
