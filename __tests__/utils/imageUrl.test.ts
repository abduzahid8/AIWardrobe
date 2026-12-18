import {
    getOptimizedImageUrl,
    getThumbnailUrl,
    getMediumImageUrl,
    getMiniImageUrl,
    getLookbookCardImageUrl,
} from '../../src/utils/imageUrl';
import {
    normalizeCatalogImageKey,
    productImageKey,
    isTrustedProductImage,
} from '../../src/utils/shopCatalogOrder';

describe('getOptimizedImageUrl', () => {
    it('returns empty string for nullish or blank inputs and preserves non-HTTP URIs', () => {
        expect(getOptimizedImageUrl(null)).toBe('');
        expect(getOptimizedImageUrl(undefined)).toBe('');
        expect(getOptimizedImageUrl('   ')).toBe('');
        expect(getOptimizedImageUrl('file:///Documents/photo.jpg')).toBe('file:///Documents/photo.jpg');
        expect(getOptimizedImageUrl('data:image/jpeg;base64,abc')).toBe('data:image/jpeg;base64,abc');
    });

    it('never alters Supabase Storage object or render URLs', () => {
        const publicObj =
            'https://fyqpifmrsftsfqibhwhy.supabase.co/storage/v1/object/public/shop-catalog/items/shirt.jpg';
        const authObj =
            'https://fyqpifmrsftsfqibhwhy.supabase.co/storage/v1/object/authenticated/wardrobe-images/u/i/thumbnail.jpg';
        const renderObj =
            'https://fyqpifmrsftsfqibhwhy.supabase.co/storage/v1/render/image/public/shop-catalog/items/shirt.jpg?width=400';

        expect(getThumbnailUrl(publicObj)).toBe(publicObj);
        expect(getMediumImageUrl(authObj)).toBe(authObj);
        expect(getMiniImageUrl(renderObj)).toBe(renderObj);
    });

    it('optimizes static.zara.net URLs, fixes malformed &w= without ?, preserves ts=, and never upscales', () => {
        const malformed =
            'https://static.zara.net/assets/public/0676/7eb0/87d64b309600/6c7c9498209f/04410012401-f1/04410012401-f1.jpg&w=1024';
        const withTs =
            'https://static.zara.net/assets/public/274d/f8e5/7f8f47ef9c88/9efa753e122c/03284326800-f1/03284326800-f1.jpg?ts=1792663763765';
        const smallExisting =
            'https://static.zara.net/assets/public/4f2e/f60a/7d914ed58cf0/0e496c42419a/02634252507-p/02634252507-p.jpg?w=200';

        const fixedThumb = getThumbnailUrl(malformed);
        expect(fixedThumb).toBe(
            'https://static.zara.net/assets/public/0676/7eb0/87d64b309600/6c7c9498209f/04410012401-f1/04410012401-f1.jpg?w=300&f=auto'
        );
        expect(getThumbnailUrl(withTs)).toBe(`${withTs}&w=300&f=auto`);
        expect(getMediumImageUrl(smallExisting)).toBe(`${smallExisting}&f=auto`);
        // Idempotent when called repeatedly
        expect(getThumbnailUrl(fixedThumb)).toBe(fixedThumb);
    });

    it('optimizes cdn.shopify.com URLs while preserving v= and never upscaling', () => {
        const raw =
            'https://cdn.shopify.com/s/files/1/0103/3987/6928/files/Aurelien_linen_soleil_trouser.jpg?v=1745832696';
        const largeWidth =
            'https://cdn.shopify.com/s/files/1/0186/1574/files/SEPT26_OU0275696_TAN_F1_R.jpg?v=1786631030&width=1000';
        const smallWidth =
            'https://cdn.shopify.com/s/files/1/0186/1574/files/SEPT26_OU0275696_TAN_F1_R.jpg?v=1786631030&width=200';

        expect(getThumbnailUrl(raw)).toBe(`${raw}&width=300`);
        expect(getThumbnailUrl(largeWidth)).toBe(
            'https://cdn.shopify.com/s/files/1/0186/1574/files/SEPT26_OU0275696_TAN_F1_R.jpg?v=1786631030&width=300'
        );
        expect(getMediumImageUrl(smallWidth)).toBe(smallWidth);
    });

    it('optimizes static.massimodutti.net with ?w= and never upscales', () => {
        const raw =
            'https://static.massimodutti.net/assets/public/9732/5128/012643789134/de8ed45855bb/00166015401-o1/00166015401-o1.jpg';
        const thumb = getThumbnailUrl(raw);
        expect(thumb).toBe(`${raw}?w=300`);
        expect(getMediumImageUrl(thumb)).toBe(thumb);
    });

    it('optimizes assets-cf.armani.com with Cloudinary path transforms without duplicating or upscaling', () => {
        const raw =
            'https://assets-cf.armani.com/image/upload/v1783944439/EM007122_TE23196_F1054_F_FW2026.jpg';
        const thumb = getThumbnailUrl(raw);
        expect(thumb).toBe(
            'https://assets-cf.armani.com/image/upload/c_limit,w_300,q_auto,f_auto/v1783944439/EM007122_TE23196_F1054_F_FW2026.jpg'
        );
        // Never duplicate or upscale
        expect(getThumbnailUrl(thumb)).toBe(thumb);
        expect(getMediumImageUrl(thumb)).toBe(thumb);
        // Downscaling a larger existing Cloudinary transform works cleanly
        expect(getMiniImageUrl(thumb)).toBe(
            'https://assets-cf.armani.com/image/upload/c_limit,w_150,q_auto,f_auto/v1783944439/EM007122_TE23196_F1054_F_FW2026.jpg'
        );
    });

    it('optimizes image.uniqlo.com with ?width= only (preserving WebP negotiation)', () => {
        const raw =
            'https://image.uniqlo.com/UQ/ST3/WesternCommon/imagesgoods/487705/item/goods_38_487705_3x4.jpg';
        expect(getThumbnailUrl(raw)).toBe(`${raw}?width=300`);
        expect(getThumbnailUrl(raw)).not.toContain('quality=');
        expect(getMediumImageUrl(`${raw}?width=200`)).toBe(`${raw}?width=200`);
    });

    it('optimizes SFCC /dw/image/v2/ URLs (sw/sh/q/imwidth) proportionally and never upscales', () => {
        const gant =
            'https://gant.com/dw/image/v2/BFLN_PRD/on/demandware.static/-/Sites-gant-master/default/dw6e0046ef/PhotoStudio/item.jpg?sw=1200&q=80';
        const selected =
            'https://images.selected.com/dw/image/v2/BDTC_PRD/on/demandware.static/-/Sites-pim-catalog/default/dwf52c032e/pim-static/SL/16101578/item.jpg?q=85&sw=1730&strip=false&sm=fit';
        const charlesTyrwhitt =
            'https://www.charlestyrwhitt.com/dw/image/v2/AAWJ_PRD/on/demandware.static/-/Sites-ctshirts-master/default/dw6c4da090/SCS/item.jpg?sw=960&sh=1200&sm=fit';
        const lacoste =
            'https://imagena1.lacoste.com/dw/image/v2/AAUP_PRD/on/demandware.static/-/Sites-master/default/dw9dd32857/BH9712_JB1_24.jpg?imwidth=1200';
        const smallConverse =
            'https://www.converse.com/dw/image/v2/BCZC_PRD/on/demandware.static/-/Sites-cnv-master-catalog/default/dw671ba3a3/item.jpg?sw=250';

        expect(getThumbnailUrl(gant)).toBe(
            'https://gant.com/dw/image/v2/BFLN_PRD/on/demandware.static/-/Sites-gant-master/default/dw6e0046ef/PhotoStudio/item.jpg?sw=300&q=75'
        );
        expect(getThumbnailUrl(selected)).toBe(
            'https://images.selected.com/dw/image/v2/BDTC_PRD/on/demandware.static/-/Sites-pim-catalog/default/dwf52c032e/pim-static/SL/16101578/item.jpg?q=75&sw=300&strip=false&sm=fit'
        );
        expect(getThumbnailUrl(charlesTyrwhitt)).toBe(
            'https://www.charlestyrwhitt.com/dw/image/v2/AAWJ_PRD/on/demandware.static/-/Sites-ctshirts-master/default/dw6c4da090/SCS/item.jpg?sw=300&sh=375&sm=fit'
        );
        expect(getThumbnailUrl(lacoste)).toBe(
            'https://imagena1.lacoste.com/dw/image/v2/AAUP_PRD/on/demandware.static/-/Sites-master/default/dw9dd32857/BH9712_JB1_24.jpg?imwidth=300'
        );
        expect(getThumbnailUrl(smallConverse)).toBe(smallConverse);
    });

    it('optimizes images.unsplash.com by lowering larger w=, scaling h=, setting q= and auto=format', () => {
        const bare = 'https://images.unsplash.com/photo-1483985988355-763728e1935b';
        const seeded = 'https://images.unsplash.com/photo-1483985988355-763728e1935b?w=800&q=80';
        const cropped = 'https://images.unsplash.com/photo-1551028719-00167b16eac5?w=400&h=500&fit=crop';
        const alreadySmall = 'https://images.unsplash.com/photo-1483985988355-763728e1935b?w=200&q=60';

        expect(getThumbnailUrl(bare)).toBe(
            'https://images.unsplash.com/photo-1483985988355-763728e1935b?w=300&q=75&auto=format'
        );
        expect(getThumbnailUrl(seeded)).toBe(
            'https://images.unsplash.com/photo-1483985988355-763728e1935b?w=300&q=75&auto=format'
        );
        expect(getThumbnailUrl(cropped)).toBe(
            'https://images.unsplash.com/photo-1551028719-00167b16eac5?w=300&h=375&fit=crop&q=75&auto=format'
        );
        expect(getThumbnailUrl(alreadySmall)).toBe(
            'https://images.unsplash.com/photo-1483985988355-763728e1935b?w=200&q=60&auto=format'
        );
    });

    it('optimizes image.hm.com, media.arket.com, and media.cos.com with ?imwidth=', () => {
        const hm = 'https://image.hm.com/assets/hm/05/06/050683abeb0d6ba17bc5e139985d069693dcdf83.jpg';
        const arket = 'https://media.arket.com/assets/006/9e/10/9e10392a5f000bdd5805352884c2adc335ff176f.jpg?imwidth=3840';
        const cos = 'https://media.cos.com/assets/001/9a/56/9a56bf8e8277650ea46d6a9d84c21383af545092_xxl-1.jpg?imwidth=1000';

        expect(getThumbnailUrl(hm)).toBe(`${hm}?imwidth=300`);
        expect(getThumbnailUrl(arket)).toBe(
            'https://media.arket.com/assets/006/9e/10/9e10392a5f000bdd5805352884c2adc335ff176f.jpg?imwidth=300'
        );
        expect(getThumbnailUrl(cos)).toBe(
            'https://media.cos.com/assets/001/9a/56/9a56bf8e8277650ea46d6a9d84c21383af545092_xxl-1.jpg?imwidth=300'
        );
        expect(getMediumImageUrl(`${hm}?imwidth=200`)).toBe(`${hm}?imwidth=200`);
    });

    it('returns unverified external hosts unchanged', () => {
        const unknown = 'https://media.loropiana.com/dam/PRODUCTS/HYBRIS/FAO/item_LARGE.jpg';
        expect(getThumbnailUrl(unknown)).toBe(unknown);
    });

    it('optimizes *.vtexassets.com file-manager-graphql and /arquivos/ids/ without upscaling', () => {
        const graphql =
            'https://canali.vtexassets.com/assets/vtex.file-manager-graphql/images/d3f94624-638e-4535-b4b7-dfd5acf8bbc8___55fcdc9efef8053172d5934e355f9aff.jpg';
        const arquivo =
            'https://canali.vtexassets.com/arquivos/ids/539022/C1134-MK02483-502_a_.jpg';
        const arquivoLarge =
            'https://canalius.vtexassets.com/arquivos/ids/373348-1200-auto/15486-AN04763-902_a_.jpg?v=123';
        const arquivoSmall =
            'https://canalius.vtexassets.com/arquivos/ids/373348-300-auto/15486-AN04763-902_a_.jpg?v=123';

        expect(getLookbookCardImageUrl(graphql)).toBe(`${graphql}?width=540&aspect=true`);
        expect(getLookbookCardImageUrl(arquivo)).toBe(
            'https://canali.vtexassets.com/arquivos/ids/539022-540-auto/C1134-MK02483-502_a_.jpg'
        );
        expect(getLookbookCardImageUrl(arquivoLarge)).toBe(
            'https://canalius.vtexassets.com/arquivos/ids/373348-540-auto/15486-AN04763-902_a_.jpg?v=123'
        );
        expect(getLookbookCardImageUrl(arquivoSmall)).toBe(arquivoSmall);
    });

    it('optimizes www.asket.com/images/ and custom Shopify storefronts with getLookbookCardImageUrl', () => {
        const asket =
            'https://www.asket.com/images/2160x1543/da8501083a/asket_fw26_looks_mens_15_exteneded_header.jpg?auto=format&q=90&w=1600';
        const asketSmall =
            'https://www.asket.com/images/2160x1543/da8501083a/asket_fw26.jpg?w=320&q=75';
        const todd =
            'https://www.toddsnyder.com/cdn/shop/files/Lookbook_Image_3of3_1280x1920.jpg?v=1771015043&width=1200';
        const toddProducts =
            'https://example-brand.com/cdn/shop/products/shirt.jpg?v=123';

        expect(getLookbookCardImageUrl(asket)).toBe(
            'https://www.asket.com/images/2160x1543/da8501083a/asket_fw26_looks_mens_15_exteneded_header.jpg?auto=format&q=82&w=540'
        );
        expect(getLookbookCardImageUrl(asketSmall)).toBe(
            'https://www.asket.com/images/2160x1543/da8501083a/asket_fw26.jpg?w=320&q=75&auto=format'
        );
        expect(getLookbookCardImageUrl(todd)).toBe(
            'https://www.toddsnyder.com/cdn/shop/files/Lookbook_Image_3of3_1280x1920.jpg?v=1771015043&width=540'
        );
        expect(getLookbookCardImageUrl(toddProducts)).toBe(
            'https://example-brand.com/cdn/shop/products/shirt.jpg?v=123&width=540'
        );
    });

    it('preserves normalizeCatalogImageKey, productImageKey, and isTrustedProductImage across all optimized CDNs', () => {
        const urls = [
            'https://static.zara.net/assets/public/0676/7eb0/87d64b309600/6c7c9498209f/04410012401-f1/04410012401-f1.jpg&w=1024',
            'https://cdn.shopify.com/s/files/1/0103/3987/6928/files/Aurelien_linen_soleil_trouser.jpg?v=1745832696',
            'https://static.massimodutti.net/assets/public/9732/5128/012643789134/de8ed45855bb/00166015401-o1/00166015401-o1.jpg',
            'https://assets-cf.armani.com/image/upload/v1783944439/EM007122_TE23196_F1054_F_FW2026.jpg',
            'https://image.uniqlo.com/UQ/ST3/WesternCommon/imagesgoods/487705/item/goods_38_487705_3x4.jpg',
            'https://gant.com/dw/image/v2/BFLN_PRD/on/demandware.static/-/Sites-gant-master/default/dw6e0046ef/PhotoStudio/item.jpg?sw=1200&q=80',
            'https://images.selected.com/dw/image/v2/BDTC_PRD/on/demandware.static/-/Sites-pim-catalog/default/dwf52c032e/pim-static/SL/16101578/item.jpg?q=85&sw=1730&strip=false&sm=fit',
            'https://www.charlestyrwhitt.com/dw/image/v2/AAWJ_PRD/on/demandware.static/-/Sites-ctshirts-master/default/dw6c4da090/SCS/item.jpg?sw=960&sh=1200&sm=fit',
            'https://image.hm.com/assets/hm/05/06/050683abeb0d6ba17bc5e139985d069693dcdf83.jpg',
            'https://media.arket.com/assets/006/9e/10/9e10392a5f000bdd5805352884c2adc335ff176f.jpg?imwidth=3840',
        ];

        for (const raw of urls) {
            const thumb = getThumbnailUrl(raw);
            const medium = getMediumImageUrl(raw);
            expect(normalizeCatalogImageKey(thumb)).toBe(normalizeCatalogImageKey(raw));
            expect(normalizeCatalogImageKey(medium)).toBe(normalizeCatalogImageKey(raw));
            expect(productImageKey({ imageUrl: thumb })).toBe(productImageKey({ imageUrl: raw }));
            expect(isTrustedProductImage(thumb)).toBe(true);
        }
    });
});
