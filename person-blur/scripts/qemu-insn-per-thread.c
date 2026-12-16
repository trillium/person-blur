/*
 * QEMU TCG plugin (QEMU 8.2 plugin API, user mode): counts guest instructions retired by each
 * guest thread. Writes one JSON line per thread when the thread exits, and one per live thread
 * when the program exits, to the file named by `out=`. The program's first thread is vcpu 0,
 * seq 0. It also records, in `marks`, that thread's count each time it passed valgrind's arm64
 * client-request sequence (four rotations of x12, then `orr x10, x10, x10`). Nothing reads the
 * marks yet: the bench only brackets its timed frames that way under valgrind, and Mesa issues
 * requests of its own on the same thread.
 *
 *   qemu-aarch64 -plugin ./libqemu-insn-per-thread.so,out=counts.jsonl ./program
 *
 * Built and used by scripts/arm64-emulation-setup.sh and scripts/arm64-count.sh.
 *
 * Counts are per translation block (added when the block starts), so they are exact for code
 * that runs a block to its end, which TCG blocks do apart from faults.
 */
#include <inttypes.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <qemu-plugin.h>

QEMU_PLUGIN_EXPORT int qemu_plugin_version = QEMU_PLUGIN_VERSION;

#define MAX_VCPUS 4096
#define MAX_MARKS 64

typedef struct {
    uint64_t insns;
    uint64_t marks[MAX_MARKS];
    unsigned n_marks;
    uint64_t seq; /* order in which this vcpu index was (re)used */
} Counter;

static Counter counters[MAX_VCPUS];
static uint64_t next_seq;
static FILE *out;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

static const uint32_t MAGIC[5] = {0x93cc0d8c, 0x93cc358c, 0x93cccd8c, 0x93ccf58c, 0xaa0a014a};

static void report(unsigned idx, const char *why)
{
    Counter *c = &counters[idx];
    pthread_mutex_lock(&lock);
    fprintf(out, "{\"vcpu\":%u,\"seq\":%" PRIu64 ",\"why\":\"%s\",\"insns\":%" PRIu64 ",\"marks\":[",
            idx, c->seq, why, c->insns);
    for (unsigned i = 0; i < c->n_marks; i++) {
        fprintf(out, "%s%" PRIu64, i ? "," : "", c->marks[i]);
    }
    fprintf(out, "]}\n");
    fflush(out);
    pthread_mutex_unlock(&lock);
}

static void vcpu_init(qemu_plugin_id_t id, unsigned int idx)
{
    if (idx >= MAX_VCPUS) {
        return;
    }
    pthread_mutex_lock(&lock);
    memset(&counters[idx], 0, sizeof(Counter));
    counters[idx].seq = next_seq++;
    pthread_mutex_unlock(&lock);
}

static void vcpu_exit(qemu_plugin_id_t id, unsigned int idx)
{
    if (idx < MAX_VCPUS) {
        report(idx, "thread-exit");
        counters[idx].insns = 0;
        counters[idx].n_marks = 0;
    }
}

static void tb_exec(unsigned int idx, void *udata)
{
    if (idx < MAX_VCPUS) {
        counters[idx].insns += (uintptr_t)udata;
    }
}

static void mark_exec(unsigned int idx, void *udata)
{
    if (idx < MAX_VCPUS && counters[idx].n_marks < MAX_MARKS) {
        Counter *c = &counters[idx];
        c->marks[c->n_marks++] = c->insns;
    }
}

static uint32_t insn_word(struct qemu_plugin_insn *insn)
{
    uint32_t w = 0;
    if (qemu_plugin_insn_size(insn) == 4) {
        memcpy(&w, qemu_plugin_insn_data(insn), 4);
    }
    return w;
}

static void tb_trans(qemu_plugin_id_t id, struct qemu_plugin_tb *tb)
{
    size_t n = qemu_plugin_tb_n_insns(tb);
    qemu_plugin_register_vcpu_tb_exec_cb(tb, tb_exec, QEMU_PLUGIN_CB_NO_REGS, (void *)(uintptr_t)n);
    /* A marker: the five words in a row inside one block. */
    for (size_t i = 4; i < n; i++) {
        int match = 1;
        for (size_t k = 0; k < 5 && match; k++) {
            match = insn_word(qemu_plugin_tb_get_insn(tb, i - 4 + k)) == MAGIC[k];
        }
        if (match) {
            qemu_plugin_register_vcpu_insn_exec_cb(qemu_plugin_tb_get_insn(tb, i), mark_exec,
                                                   QEMU_PLUGIN_CB_NO_REGS, NULL);
        }
    }
}

static void at_exit(qemu_plugin_id_t id, void *p)
{
    for (unsigned i = 0; i < MAX_VCPUS; i++) {
        if (counters[i].insns) {
            report(i, "program-exit");
        }
    }
}

QEMU_PLUGIN_EXPORT int qemu_plugin_install(qemu_plugin_id_t id, const qemu_info_t *info, int argc,
                                           char **argv)
{
    const char *path = NULL;
    for (int i = 0; i < argc; i++) {
        if (strncmp(argv[i], "out=", 4) == 0) {
            path = argv[i] + 4;
        }
    }
    out = path ? fopen(path, "w") : stderr;
    if (!out) {
        return -1;
    }
    qemu_plugin_register_vcpu_init_cb(id, vcpu_init);
    qemu_plugin_register_vcpu_exit_cb(id, vcpu_exit);
    qemu_plugin_register_vcpu_tb_trans_cb(id, tb_trans);
    qemu_plugin_register_atexit_cb(id, at_exit, NULL);
    return 0;
}
