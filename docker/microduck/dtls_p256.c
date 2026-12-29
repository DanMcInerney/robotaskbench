/* What noble's GStreamer lacks of the robot's: `mediad`'s DTLS key on P-256.
 *
 * The board's GStreamer 1.28 makes an ECDSA P-256 certificate, one a process; noble's 1.24.2 makes an RSA 2048 one
 * (gstdtlscertificate.c's init_generated: RSA_new, RSA_generate_key_ex, EVP_PKEY_assign). A stock client that offers only
 * ECDSA's ciphers, as aiortc 1.14 does, then gets "no shared cipher", from a robot it would connect to. So under
 * LD_PRELOAD in `mediad`'s unit (rtb/robots/microduck/os.py), the RSA key that plugin asks for is a P-256 one: the plugin
 * signs its certificate with whatever key it holds, by SHA-256, as 1.28's does.
 *
 * The prototypes are written out, since only the plugin's own calls are wrapped and the image has no OpenSSL headers.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>

#define EVP_PKEY_RSA 6
#define EVP_PKEY_EC 408
#define NID_X9_62_prime256v1 415
#define OPENSSL_EC_NAMED_CURVE 1

/* By its own handle: GStreamer loads the plugin, and so libcrypto, out of the global scope RTLD_NEXT searches. */
static void *symbol(const char *name)
{
    void *found = dlsym(dlopen("libcrypto.so.3", RTLD_NOW), name);

    if (!found) {
        fprintf(stderr, "dtls_p256: libcrypto has no %s\n", name);
        abort();
    }
    return found;
}

static void *wanted;  /* the RSA object whose generation this skipped, the one key EVP_PKEY_assign changes */

int RSA_generate_key_ex(void *rsa, int bits, void *e, void *cb)
{
    (void)bits;
    (void)e;
    (void)cb;
    wanted = rsa;
    return 1;
}

int EVP_PKEY_assign(void *pkey, int type, void *key)
{
    int (*assign)(void *, int, void *) = symbol("EVP_PKEY_assign");

    if (type == EVP_PKEY_RSA && key == wanted) {
        void *(*curve)(int) = symbol("EC_KEY_new_by_curve_name");
        int (*generate)(void *) = symbol("EC_KEY_generate_key");
        void (*named)(void *, int) = symbol("EC_KEY_set_asn1_flag");
        void (*free_rsa)(void *) = symbol("RSA_free");
        void *ec = curve(NID_X9_62_prime256v1);

        wanted = NULL;
        if (!ec || !generate(ec)) {
            fprintf(stderr, "dtls_p256: could not make a P-256 key\n");
            abort();
        }
        named(ec, OPENSSL_EC_NAMED_CURVE);
        free_rsa(key);
        return assign(pkey, EVP_PKEY_EC, ec);
    }
    return assign(pkey, type, key);
}
