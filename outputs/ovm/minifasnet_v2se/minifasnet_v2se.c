#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <limits.h>
#define USE_CNN2_API                    1
#if USE_CNN2_API
#include "ovt_cnn2.h"
#else
#include "ovt_cnn.h"
#endif
#include "user_common.h"

//==============================================================================
//Local Macro
//==============================================================================

/* Config. */

/* Constants. */
#define INPUT_WIDTH                     128
#define INPUT_HEIGHT                    128
#define INPUT_CHANNEL                   3
#define INPUT_QLEN                      8
#define INPUT_LIST                      "input.txt"

#define GRAPH_ID                        0
#define OVM_FILENAME                    "E:/ov4600_models/liveness_detection/facenox/outputs/ovm/minifasnet_v2se/minifasnet_v2se.ovm"
#define OUTPUT_FORMAT                   "./output/%04d"

/* Functions. */
#if !defined(_INFRASTRUCTURE_SETUP)
#define _INFRASTRUCTURE_SETUP(...)      ((void)0)
#else
#warning Compiling with compile switch -D_INFRASTRUCTURE_SETUP=
#endif

#if !defined(_INFRASTRUCTURE_TEARDOWN)
#define _INFRASTRUCTURE_TEARDOWN(...)   ((void)0)
#else
#warning Compiling with compile switch -D_INFRASTRUCTURE_TEARDOWN=
#endif

/* Select the appropriate inference engine API. */
#if USE_CNN2_API
/** \see `ovt_cnn2.h` for more information.
CNNAPI int cnn2_inference(void *hdl, void *input);
*/
#define CNN_INFERENCE()                 cnn2_inference(hdl, input)
#else
#define CNN_INFERENCE()                 cnn_inference(hdl, input, INPUT_WIDTH, INPUT_HEIGHT)
#endif

//==============================================================================
//Local Type
//==============================================================================

//==============================================================================
//Declaration
//==============================================================================

//==============================================================================
//Global
//==============================================================================

static const char *g_ovm_filename = OVM_FILENAME;
static int g_gid = GRAPH_ID;
static const char *g_output_format = OUTPUT_FORMAT;
static const char *g_input_list = INPUT_LIST;

//==============================================================================
//API
//==============================================================================

static void _load_image(char *filename, uint8_t *out, int frame_index)
{
    // LOAD_IMAGE_YUV(filename, out, frame_index);
    log_info_lnum("Please implement _load_image().\n");
    exit(-1);
}

int test_dut(void)
{
    int ret = 0;
    char *loadable = NULL;
    size_t filesize = 0;
    void *hdl = NULL;
    uint8_t *input = NULL;
    void *output = NULL;
    float *output_f = NULL;

    DBG_PRINT("\n\nRuntime:\n");
    DBG_PRINT("g_ovm_filename = \"%s\"\n", g_ovm_filename);
    DBG_PRINT("g_output_format = \"%s\"\n", g_output_format);
    DBG_PRINT("g_input_list = \"%s\"\n", g_input_list);

    /* Debug level. */
    cnn_set_debug(0);
    cnn_set_verbose(0, 0);

    /* Register infrastructure callbacks. */
    cnn_printf_register(printf);
    cnn_malloc_register(malloc);
    cnn_free_register(free);
    cnn_getclk_register(npu_get_clk, npu_get_ddrbw);

    /* Prepare CNN model from file system to system memory. */
    loadable = LOAD_OVM(g_ovm_filename, &filesize);
    if(!loadable)
    {
        log_info_lnum("_get_loadable failed\n");
        ret = -1;
        goto __return__;
    }

    /* OS specific. */
    _INFRASTRUCTURE_SETUP();

    /* Initialize and load CNN model. */
#if USE_CNN2_API
    /** \see `ovt_cnn2.h` for more information.
    enum cnn_csc_e {
        CNN_CSC_NONE                = 0,    ///< No color space conversion.
        CNN_CSC_YUV_TO_RGB          = 1,    ///< OvYUV420 to RGB(planar) conversion; red on channel[0].
        CNN_CSC_YUV_TO_BGR          = 2,    ///< OvYUV420 to BGR(planar) conversion; blue on channel[0].
        CNN_CSC_YUV_TO_RGB_OFFSET   = 3,    ///< OvYUV420 to RGB(planar) conversion + offset; red on channel[0].
        CNN_CSC_YUV_TO_BGR_OFFSET   = 4,    ///< OvYUV420 to BGR(planar) conversion + offset; blue on channel[0].
    };

    CNNAPI void *cnn2_load(
        char *loadable,
        size_t filesize,
        void**cb_custom_cfg,
        void**cb_custom_exe,
        void *heap,
        size_t heap_size,
        int32_t gid,
        cnn_std_t *std,
        int32_t csc_mode);
    */
    hdl = cnn2_load(CNN_ALIGN(loadable), filesize, (void**)NULL, (void**)NULL, NULL, 0, g_gid, NULL, CNN_CSC_NONE);
#else
    hdl = cnn_load(CNN_ALIGN(loadable), filesize, (void**)NULL, (void**)NULL);
#endif
    if(!hdl)
    {
        log_info_lnum("cnn_load failed\n");
        ret = -1;
        goto __return__;
    }

    /* Query available graphs; usually this step is omitted since owner of OVM should be aware. */
    size_t graph_count = 0;
    ret = cnn_get_graph_count(hdl, &graph_count);
    if(ret)
    {
        log_info_lnum("cnn_get_graph_count failed\n");
        ret = -1;
        goto __return__;
    }

    for(int i = 0; i < graph_count; i++)
    {
        char *name;
        char *descriptor;
        cnn_get_graph_name(hdl, i, &name);
        cnn_get_graph_doc_string(hdl, i, &descriptor);
        log_info_lnum("graph[%d] name=\"%s\" descriptor=\"%s\"\n", i, name, descriptor);
    }

#if USE_CNN2_API
    /** For cnn2 API, graph ID is fixed during load time; calling cnn_set_graph_active() will return error. */
#else
    /* Set active graph; since we are owner of model, we know which graph we want to execute. */
    ret = cnn_set_graph_active(hdl, g_gid);
    if(ret)
    {
        ret = -1;
        goto __return__;
    }
#endif

    /* Get list of output tensor(s); graph can output multiple tensors. */
    /* Only static graph is supported now, so tensor IDs are constant.*/
    /* Usually this step is omitted since owner of OVM should be aware. */
    size_t output_count = 0;
    int32_t *output_tensors = NULL;
    ret = cnn_get_output_list(hdl, &output_count, &output_tensors);
    if(ret)
    {
        ret = -1;
        goto __return__;
    }

    for(int output_index = 0; output_index < output_count; output_index++)
    {
        log_info_lnum("Output[%d] ID = %d\n", output_index, output_tensors[output_index]);
    }

    /* Prepare input list. */
    log_info_lnum("Preparing input\n");

    usr_list *plist_in = _get_paths((char*)INPUT_LIST);
    char **paths_in = (char **)_list_to_array(plist_in);
    int m = plist_in->size;

    /* For actual runtime, YUV frame luma_width/luma_height to be aligned to 8.
    * For RGB frame, there is no restriction.
    * Below allocation is for worst case scenario (YUV input).
    */
    input = (uint8_t *)malloc(((INPUT_WIDTH + 7) / 8 * 8) * ((INPUT_HEIGHT + 7) / 8 * 8) * INPUT_CHANNEL * sizeof(uint8_t));

    log_info_lnum("Starting loop\n");
    for(int i = 0; i < m; i++)
    {
        if(paths_in[i][0] == '#') continue;

        /* Get input. */
        log_info_lnum("Processing image %s\n", paths_in[i]);
        _load_image(paths_in[i], input, i);
        log_info_lnum("Input buffer address 0x%lx (%d x %d x %d)\n", (intptr_t)input, INPUT_WIDTH, INPUT_HEIGHT, INPUT_CHANNEL);

        /* Run inference. */
        ret = CNN_INFERENCE();
        if(ret)
        {
            log_info_lnum("cnn_inference failed\n");
            ret = -1;
            goto __return__;
        }

        /* Wait for done; non-blocking mode. */
        ret = cnn_wait_done(hdl);
        if(ret)
        {
            log_info_lnum("cnn_wait_done failed\n");
            ret = -1;
            goto __return__;
        }

        size_t element_count;
        /* Retrieve output using the tensor ID; either fixed-point, floating-point, or both. */
        /* In this example, cnn_get_output() is not required; shown just for usage illustration. */
        ret = cnn_get_output(hdl, output_tensors[0], &output, &element_count, NULL);
        if(ret)
        {
            log_info_lnum("cnn_get_output failed\n");
            ret = -1;
            goto __return__;
        }
        log_info_lnum("Output elements (%d)\n", element_count);

        ret = cnn_get_output_f(hdl, output_tensors[0], &output_f, &element_count);
        if(ret)
        {
            log_info_lnum("cnn_get_output_f failed\n");
            ret = -1;
            goto __return__;
        }
        log_info_lnum("Output float elements (%d)\n", element_count);

        /* Process result of inference. */
        log_info_lnum("Post processing\n");

        char outfile[256] = { 0 };
        char tempstr[256] = { 0 };
        snprintf(tempstr, 256, OUTPUT_FORMAT, i);
        snprintf(outfile, 256, "%s.bin", tempstr);
        log_info_lnum("Saving prediction %s\n", outfile);
        FILE *fp = fopen(outfile, "wb");
        if(fp)
        {
            log_info_lnum("writing to file %s\n", outfile);
            size_t element_count;
            int32_t qlen;

            ret = cnn_get_output(hdl, output_tensors[0], NULL, &element_count, &qlen);
            if(ret)
            {
                ret = -1;
                goto __return__;
            }

            int qsize = qlen <= 8 ? 1 : qlen <= 16 ? 2 : 4;
            log_info_lnum("qsize %d\n", qsize);
			fwrite(&element_count, sizeof(int32_t), 1, fp);
            fwrite(output_f, sizeof(float), element_count, fp);
            fclose(fp);
        }
        else
        {
            log_info_lnum("fopen %s failed\n", outfile);
        }

        /* Deallocate resources related to this inference. */
        cnn_free_output(hdl);

        log_info_lnum("Frame #%d done\n\n", i);
    }

__return__:
    _free_input(input);
    ret = cnn_unload(hdl);
    if(ret) ret = -1;

    /* Ensure model remains valid in system memory during the lifespan from cnn_load() to cnn_unload(). */
    _free_model(loadable);

    /* OS specific. */
    _INFRASTRUCTURE_TEARDOWN();

    return ret;
}
