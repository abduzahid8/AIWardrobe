export async function GET(): Promise<Response> {
  const secret = process.env.ENHANCE_COMPUTE_SECRET;
  const configured = typeof secret === 'string' && secret.trim().length >= 32;

  return Response.json(
    {
      status: 'ok',
      configured,
    },
    {
      status: 200,
      headers: { 'Cache-Control': 'no-store' },
    },
  );
}
