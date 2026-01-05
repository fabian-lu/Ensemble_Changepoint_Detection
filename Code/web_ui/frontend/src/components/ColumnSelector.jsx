import { useState, useEffect } from 'react';
import { Calendar, TrendingUp, AlertTriangle, CheckCircle } from 'lucide-react';
import { Button } from '@/components/ui/button.jsx';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card.jsx';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select.jsx';
import { Alert, AlertDescription } from '@/components/ui/alert.jsx';
import { Badge } from '@/components/ui/badge.jsx';
import api from '../services/api.js';

const ColumnSelector = ({ uploadResult, onColumnsSelected }) => {
  const [dateColumn, setDateColumn] = useState('');
  const [valueColumn, setValueColumn] = useState('');
  const [validating, setValidating] = useState(false);
  const [validation, setValidation] = useState(null);

  useEffect(() => {
    if (uploadResult?.columns) {
      // Use detected candidates from backend if available, otherwise auto-detect
      let dateCol, valueCol;
      
      if (uploadResult.date_candidates?.length > 0) {
        dateCol = uploadResult.date_candidates[0];
      } else {
        // Fallback to frontend detection
        dateCol = uploadResult.columns.find(col => 
          col.toLowerCase().includes('date') || 
          col.toLowerCase().includes('time') ||
          col.toLowerCase().includes('timestamp')
        ) || uploadResult.columns[0];
      }
      
      if (uploadResult.value_candidates?.length > 0) {
        valueCol = uploadResult.value_candidates[0];
      } else {
        // Fallback to frontend detection
        valueCol = uploadResult.columns.find(col => 
          col.toLowerCase().includes('value') || 
          col.toLowerCase().includes('price') ||
          col.toLowerCase().includes('amount') ||
          col.toLowerCase().includes('count')
        ) || uploadResult.columns.find(col => col !== dateCol);
      }
      
      setDateColumn(dateCol);
      setValueColumn(valueCol);
    }
  }, [uploadResult]);

  const validateColumns = async () => {
    if (!dateColumn || !valueColumn) return;
    
    setValidating(true);
    try {
      const result = await api.validateColumns(
        uploadResult.csv_data, 
        dateColumn, 
        valueColumn
      );
      setValidation(result);
      
      if (result.valid) {
        onColumnsSelected({
          dateColumn,
          valueColumn,
          validation: result
        });
      }
    } catch (err) {
      setValidation({
        valid: false,
        errors: [err.message]
      });
    } finally {
      setValidating(false);
    }
  };

  const canValidate = dateColumn && valueColumn && dateColumn !== valueColumn;

  return (
    <Card className="w-full">
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <TrendingUp className="h-5 w-5" />
          Column Selection
        </CardTitle>
        <CardDescription>
          Select which columns contain your date and value data
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        {/* Data Preview */}
        {uploadResult?.preview && (
          <div className="space-y-2">
            <h4 className="text-sm font-medium">Data Preview</h4>
            <div className="border rounded-lg overflow-hidden">
              <div className="overflow-x-auto">
                <table className="w-full text-sm">
                  <thead className="bg-muted">
                    <tr>
                      {uploadResult.columns.map((col, idx) => (
                        <th key={idx} className="px-3 py-2 text-left font-medium">
                          {col}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {uploadResult.preview.slice(0, 3).map((row, idx) => (
                      <tr key={idx} className="border-t">
                        {uploadResult.columns.map((col, colIdx) => (
                          <td key={colIdx} className="px-3 py-2">
                            {String(row[col] || '').substring(0, 20)}
                            {String(row[col] || '').length > 20 && '...'}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}

        {/* Column Selectors */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="space-y-2">
            <label className="text-sm font-medium flex items-center gap-2">
              <Calendar className="h-4 w-4" />
              Date Column
            </label>
            <Select value={dateColumn} onValueChange={setDateColumn}>
              <SelectTrigger>
                <SelectValue placeholder="Select date column" />
              </SelectTrigger>
              <SelectContent>
                {uploadResult?.columns.map((col) => (
                  <SelectItem key={col} value={col}>
                    {col}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>

          <div className="space-y-2">
            <label className="text-sm font-medium flex items-center gap-2">
              <TrendingUp className="h-4 w-4" />
              Value Column
            </label>
            <Select value={valueColumn} onValueChange={setValueColumn}>
              <SelectTrigger>
                <SelectValue placeholder="Select value column" />
              </SelectTrigger>
              <SelectContent>
                {uploadResult?.columns.map((col) => (
                  <SelectItem key={col} value={col}>
                    {col}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
        </div>

        {/* Validate Button */}
        <div className="flex justify-center">
          <Button 
            onClick={validateColumns}
            disabled={!canValidate || validating}
            className="w-full md:w-auto"
          >
            {validating ? 'Validating...' : 'Validate Columns'}
          </Button>
        </div>

        {/* Validation Results */}
        {validation && (
          <div className="space-y-2">
            {validation.valid ? (
              <Alert>
                <CheckCircle className="h-4 w-4" />
                <AlertDescription>
                  <div className="space-y-2">
                    <p>Column selection is valid!</p>
                    {validation.suggestions?.length > 0 && (
                      <div className="space-y-1">
                        {validation.suggestions.map((suggestion, idx) => (
                          <Badge key={idx} variant="secondary" className="mr-1">
                            {suggestion}
                          </Badge>
                        ))}
                      </div>
                    )}
                  </div>
                </AlertDescription>
              </Alert>
            ) : (
              <Alert variant="destructive">
                <AlertTriangle className="h-4 w-4" />
                <AlertDescription>
                  <div className="space-y-1">
                    {validation.errors?.map((error, idx) => (
                      <p key={idx}>{error}</p>
                    ))}
                  </div>
                </AlertDescription>
              </Alert>
            )}

            {validation.warnings?.length > 0 && (
              <Alert>
                <AlertTriangle className="h-4 w-4" />
                <AlertDescription>
                  <div className="space-y-1">
                    <p className="font-medium">Warnings:</p>
                    {validation.warnings.map((warning, idx) => (
                      <p key={idx} className="text-sm">{warning}</p>
                    ))}
                  </div>
                </AlertDescription>
              </Alert>
            )}
          </div>
        )}
      </CardContent>
    </Card>
  );
};

export default ColumnSelector;

