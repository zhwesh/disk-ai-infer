/**
 * 磁盘连续写入测试。
 *
 * 以1MiB块写入指定大小的文件，每256MiB执行fdatasync；
 * 输出进度、耗时与错误，用于复现大文件写入故障。
 */
#define _GNU_SOURCE

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

/**
 * 获取单调时钟毫秒数。
 * @returns 毫秒数
 */
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

/**
 * 写入指定字节数。
 * @param fd 文件描述符
 * @param buf 缓冲区
 * @param bytes 字节数
 * @returns 成功返回0，失败返回-1
 */
static int write_all(int fd, const char* buf, size_t bytes) {
    size_t done = 0;
    while (done < bytes) {
        const ssize_t n = write(fd, buf + done, bytes - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        done += (size_t)n;
    }
    return 0;
}

/**
 * 程序入口。
 * @param argc 参数数量
 * @param argv 参数数组
 * @returns 退出码
 */
int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "用法: %s <path> [GB]\n", argv[0]);
        return 1;
    }

    const char* path = argv[1];
    const int gb = argc > 2 ? atoi(argv[2]) : 5;
    if (gb <= 0) {
        fprintf(stderr, "GB必须为正整数\n");
        return 1;
    }

    const size_t chunk = 1024 * 1024;
    const size_t total = (size_t)gb * 1024ULL * 1024ULL * 1024ULL;
    const size_t flush_bytes = 256ULL * 1024ULL * 1024ULL;

    char* buf = (char*)malloc(chunk);
    if (buf == NULL) {
        perror("malloc");
        return 1;
    }
    memset(buf, 0x5A, chunk);

    const int fd = open(path, O_CREAT | O_WRONLY | O_TRUNC, 0644);
    if (fd < 0) {
        perror("open");
        free(buf);
        return 1;
    }

    const double t0 = now_ms();
    size_t written = 0;
    size_t since_flush = 0;
    int rc = 0;

    while (written < total) {
        const size_t n = (total - written) < chunk ? (total - written) : chunk;
        if (write_all(fd, buf, n) != 0) {
            perror("write");
            rc = 1;
            break;
        }
        written += n;
        since_flush += n;
        if (since_flush >= flush_bytes) {
            if (fdatasync(fd) != 0) {
                perror("fdatasync");
                rc = 1;
                break;
            }
            since_flush = 0;
            printf("written=%zu MB elapsed=%.1f s\n", written >> 20, (now_ms() - t0) / 1000.0);
            fflush(stdout);
        }
    }

    if (rc == 0 && fdatasync(fd) != 0) {
        perror("fdatasync final");
        rc = 1;
    }
    close(fd);
    free(buf);

    if (rc != 0) return 1;

    const double dt = (now_ms() - t0) / 1000.0;
    printf("done bytes=%zu elapsed=%.2f s throughput=%.1f MB/s\n", total, dt,
           total / 1048576.0 / dt);
    return 0;
}
