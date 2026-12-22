#include <errno.h>
#include <inttypes.h>
#include <libproc.h>
#include <limits.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/resource.h>
#include <unistd.h>

struct process_sample {
    pid_t pid;
    struct rusage_info_v4 usage;
};

static bool process_info(pid_t pid, pid_t parent, struct proc_bsdinfo *info)
{
    return proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, info, sizeof(*info)) == sizeof(*info)
        && info->pbi_uid == geteuid()
        && (parent == 0 || info->pbi_ppid == (uint32_t)parent);
}

static bool read_usage(pid_t pid, struct rusage_info_v4 *usage)
{
    return proc_pid_rusage(pid, RUSAGE_INFO_V4, (rusage_info_t *)usage) == 0
        && usage->ri_proc_exit_abstime == 0;
}

static bool sample_process(pid_t pid, pid_t parent, struct process_sample *sample)
{
    struct proc_bsdinfo before, after;
    if (!process_info(pid, parent, &before) || !read_usage(pid, &sample->usage)
        || !process_info(pid, parent, &after)) {
        return false;
    }
    // A process can exit and have its PID recycled between enumeration and sampling.
    if (before.pbi_start_tvsec != after.pbi_start_tvsec
        || before.pbi_start_tvusec != after.pbi_start_tvusec) {
        return false;
    }
    sample->pid = pid;
    return true;
}

static bool contains_pid(const struct process_sample *samples, int count, pid_t pid)
{
    for (int index = 0; index < count; index++) {
        if (samples[index].pid == pid) {
            return true;
        }
    }
    return false;
}

static int collect_tree(const struct process_sample *root, struct process_sample *samples,
                        pid_t *children, int capacity)
{
    int count = 1;
    samples[0] = *root;
    for (int index = 0; index < count; index++) {
        const struct process_sample *parent = &samples[index];
        errno = 0;
        int child_count = proc_listchildpids(parent->pid, children, capacity * (int)sizeof(*children));
        if (child_count < 0 || (child_count == 0 && errno != 0) || child_count >= capacity) {
            return -1;
        }
        struct rusage_info_v4 current;
        if (!read_usage(parent->pid, &current)
            || current.ri_proc_start_abstime != parent->usage.ri_proc_start_abstime) {
            continue;
        }
        for (int child = 0; child < child_count; child++) {
            pid_t pid = children[child];
            if (contains_pid(samples, count, pid)) {
                continue;
            }
            struct process_sample sample;
            if (sample_process(pid, parent->pid, &sample)) {
                if (count == capacity) {
                    return -1;
                }
                samples[count++] = sample;
            }
        }
    }
    return count;
}

static void print_sample(const struct process_sample *sample)
{
    const struct rusage_info_v4 *usage = &sample->usage;
    printf("{\"pid\":%d,\"start_abstime\":%" PRIu64 ",\"rss_bytes\":%" PRIu64
           ",\"physical_footprint_bytes\":%" PRIu64 ",\"disk_read_bytes\":%" PRIu64
           ",\"disk_write_bytes\":%" PRIu64 "}",
           sample->pid, usage->ri_proc_start_abstime, usage->ri_resident_size, usage->ri_phys_footprint,
           usage->ri_diskio_bytesread, usage->ri_diskio_byteswritten);
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fputs("usage: sample_macos ROOT_PID\n", stderr);
        return EXIT_FAILURE;
    }
    char *end;
    errno = 0;
    long pid = strtol(argv[1], &end, 10);
    if (argv[1][0] < '0' || argv[1][0] > '9' || *end != '\0' || errno == ERANGE
        || pid <= 0 || pid > INT_MAX) {
        fputs("ROOT_PID must be a positive process ID\n", stderr);
        return EXIT_FAILURE;
    }
    struct process_sample root;
    if (!sample_process((pid_t)pid, 0, &root)) {
        fputs("root must be a live process owned by the current user\n", stderr);
        return EXIT_FAILURE;
    }

    int capacity = proc_listchildpids(root.pid, NULL, 0);
    if (capacity <= 0 || capacity > INT_MAX / (int)sizeof(pid_t)) {
        fputs("could not size the process list\n", stderr);
        return EXIT_FAILURE;
    }
    pid_t *children = calloc((size_t)capacity, sizeof(*children));
    struct process_sample *samples = calloc((size_t)capacity, sizeof(*samples));
    if (!children || !samples) {
        fputs("could not allocate the process list\n", stderr);
        free(children);
        free(samples);
        return EXIT_FAILURE;
    }
    int count = collect_tree(&root, samples, children, capacity);
    free(children);
    struct process_sample current;
    if (count < 0 || !sample_process(root.pid, 0, &current)
        || current.usage.ri_proc_start_abstime != root.usage.ri_proc_start_abstime) {
        fputs("could not complete the process snapshot\n", stderr);
        free(samples);
        return EXIT_FAILURE;
    }

    fputs("{\"processes\":[", stdout);
    for (int index = 0; index < count; index++) {
        if (index > 0) {
            putchar(',');
        }
        print_sample(&samples[index]);
    }
    puts("]}");
    free(samples);
    return EXIT_SUCCESS;
}
