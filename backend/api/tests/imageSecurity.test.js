import { jest } from '@jest/globals';
import { isPrivateOrReservedIp, loadSafeImageBuffer, validateRemoteImageUrl } from '../services/imageSecurity.js';

describe('image security boundaries', () => {
  test.each([
    '0.0.0.0',
    '10.0.0.1',
    '127.0.0.1',
    '169.254.169.254',
    '192.168.1.1',
    '::',
    '::1',
    '::ffff:127.0.0.1',
    'fc00::1',
    'fe80::1',
  ])('blocks private or reserved address %s', (address) => {
    expect(isPrivateOrReservedIp(address)).toBe(true);
  });

  test('rejects mixed public/private DNS answers before fetching', async () => {
    await expect(
      validateRemoteImageUrl('https://rebind.example/image.png', {
        dnsLookup: async () => [
          { address: '93.184.216.34', family: 4 },
          { address: '10.0.0.2', family: 4 },
        ],
      })
    ).rejects.toMatchObject({ statusCode: 422, code: 'ssrf_blocked' });
  });

  test('revalidates redirect destinations and never fetches a private target', async () => {
    const fetchImpl = jest.fn(async () => new Response(null, {
      status: 302,
      headers: { Location: 'https://169.254.169.254/latest/meta-data/' },
    }));

    await expect(
      loadSafeImageBuffer('https://public.example/image.png', {
        fetchImpl,
        dnsLookup: async () => [{ address: '93.184.216.34', family: 4 }],
      })
    ).rejects.toMatchObject({ statusCode: 422, code: 'ssrf_blocked' });
    expect(fetchImpl).toHaveBeenCalledTimes(1);
  });
});
