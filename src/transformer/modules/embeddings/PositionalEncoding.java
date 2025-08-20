package transformer.modules.embeddings;

import datastruct.Matrix;
import net.Dropout;
import net.initializer.Initializer;

public class PositionalEncoding {

    private int dModel;
    private int maxLength;
    private double dropoutRate;
    private Matrix peTable;

    private Dropout dropoutMask;

    public PositionalEncoding(int dModel, int maxLength, double dropoutRate) {
        this.dModel = dModel;
        this.maxLength = maxLength;
        this.dropoutRate = dropoutRate;
        peTable = Initializer.init(maxLength, dModel, Initializer.InitType.ZERO);
        dropoutMask = new Dropout(dropoutRate);
        createPETable();
    }

    private void createPETable() {
        for(int pos=0;pos<maxLength;pos++) {
            double[] vector = new double[dModel];

            for(int i=0;i<dModel;i++) {
                int k = i / 2;
                double ang = pos / Math.pow(10000.0, (2.0 * k) / dModel);
                vector[i] = (i % 2 == 0) ? Math.sin(ang) : Math.cos(ang);
            }
            peTable.setRow(pos, vector);
        }
    }

    public Matrix forward(Matrix tokenEmbeddings, boolean training) {
        int seqLen = tokenEmbeddings.getRowDim();
        assert seqLen <= maxLength : "seqLen must be <= maxLength";

        Matrix peSliced = peTable.sliceRows(seqLen);
        Matrix res = tokenEmbeddings.addMat(peSliced);

        res = dropoutMask.forward(res, training);

        return res;
    }

    public Matrix backward(Matrix dY) {
        Matrix dX = dropoutMask.backward(dY);
        return dX;
    }
}
